#!/usr/bin/env python3
"""
XadrezIA - Chess AI with Monte Carlo Tree Search and Deep Q-Learning

Modos:
  - train:    IA vs IA com treinamento (sem interface gráfica)
  - watch:    IA vs IA com interface gráfica
  - play:     Humano vs IA
  - evaluate: IA vs IA sem treinamento

Uso:
  python main.py --mode train --simulations 500 --games 100
  python main.py --mode play --color white --simulations 800
  python main.py --mode watch --simulations 300
"""
import argparse
import logging
import os
import sys

# Garantir que podemos importar src/ de qualquer lugar
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import chess

from src.config import (
    print_system_info,
    FPS_LIMIT, ANA_MODEL_PATH, PEDRO_MODEL_PATH,
)
from src.dqn_agent import DQNAgent, board_to_input
from src.game import GameState, calculate_reward, get_opening_move
from src.mcts import mcts

# ── Logging ────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log', mode='a'),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
#  TRAINING (headless)
# ═══════════════════════════════════════════════════════════════
def train_mode(args):
    """Modo treinamento: IA vs IA sem interface gráfica."""
    logger.info("🧠 Iniciando modo TREINAMENTO (%d jogos, %d simulações/jogada)",
                 args.games, args.simulations)

    agent_white = DQNAgent("Ana")
    agent_black = DQNAgent("Pedro")

    agent_white.load(ANA_MODEL_PATH)
    agent_black.load(PEDRO_MODEL_PATH)

    game = GameState()
    paused = False

    for episode in range(1, args.games + 1):
        game.reset()

        while not game.is_over():
            if paused:
                continue

            state = board_to_input(game.board)
            turn = game.board.turn

            # Usar opening book nas primeiras jogadas
            if game.opening_move_count < game.opening_moves:
                book_move = get_opening_move(game.board)
                if book_move:
                    game.board.push(book_move)
                    game.opening_move_count += 1
                    continue

            # MCTS para escolher o movimento
            move = mcts(game.board, args.simulations)
            if move is None:
                break

            # Calcular recompensa
            is_rep = game.is_repetitive()
            reward = calculate_reward(game.board, move, turn, is_rep)

            # Executar movimento
            game.board.push(move)
            game.move_count += 1
            if turn == chess.WHITE:
                game.white_move_count += 1
            else:
                game.black_move_count += 1

            # Armazenar experiência
            next_state = board_to_input(game.board)
            done = game.is_over()

            if turn == chess.WHITE:
                agent_white.remember(state, move, reward, next_state, done)
            else:
                agent_black.remember(state, move, reward, next_state, done)

            # Checar repetição excessiva
            if game.is_repetitive():
                game.repetitive_moves += 1
                if game.repetitive_moves > MAX_REPETITIVE_MOVES * 2:
                    game.board.reset()
                    break

        # Fim do jogo
        game.finalize()

        # Treinar agentes
        agent_white.replay()
        agent_black.replay()

        # Salvar a cada N jogos
        if episode % args.save_interval == 0:
            agent_white.save(ANA_MODEL_PATH)
            agent_black.save(PEDRO_MODEL_PATH)

        # Log de progresso
        if episode % max(1, args.games // 20) == 0:
            logger.info("📊 Episódio %d/%d | ε: %.3f/%.3f | Vencedor: %s",
                         episode, args.games,
                         agent_white.get_epsilon(), agent_black.get_epsilon(),
                         game.winner or "?")

    # Salvar modelos finais
    agent_white.save(ANA_MODEL_PATH)
    agent_black.save(PEDRO_MODEL_PATH)
    logger.info("✅ Treinamento concluído! Modelos salvos em %s", ANA_MODEL_PATH)


# ═══════════════════════════════════════════════════════════════
#  WATCH (IA vs IA com GUI)
# ═══════════════════════════════════════════════════════════════
def watch_mode(args):
    """Modo assistir: IA vs IA com interface gráfica."""
    from src.gui import ChessGUI

    logger.info("🎬 Modo ASSISTIR: IA vs IA (%d simulações)", args.simulations)

    os.environ['SDL_VIDEO_CENTERED'] = '1'

    agent_white = DQNAgent("Ana")
    agent_black = DQNAgent("Pedro")
    agent_white.load(ANA_MODEL_PATH)
    agent_black.load(PEDRO_MODEL_PATH)

    gui = ChessGUI(human_color=None)
    game = GameState()
    paused = False

    while gui.running:
        event = gui.handle_events()
        if event == 'quit':
            break
        elif event == 'reset':
            game.reset()
            continue
        elif event == 'toggle_pause':
            paused = not paused
            logger.info("⏸️  %s", "Pausado" if paused else "Continuando")
            continue

        if paused or game.is_over():
            if game.is_over():
                game.finalize()
            gui.draw(game.board, game, status_text="Pressione R para reiniciar")
            continue

        # Movimento das IAs
        turn = game.board.turn

        # Opening book
        if game.opening_move_count < game.opening_moves:
            book_move = get_opening_move(game.board)
            if book_move:
                game.board.push(book_move)
                game.opening_move_count += 1
                gui.last_move = book_move
                continue

        # MCTS
        state = board_to_input(game.board)
        move = mcts(game.board, args.simulations)
        if move is None:
            break

        game.board.push(move)
        game.move_count += 1
        if turn == chess.WHITE:
            game.white_move_count += 1
        else:
            game.black_move_count += 1

        gui.last_move = move

        # Treinamento em background (não bloqueante)
        next_state = board_to_input(game.board)
        done = game.is_over()
        if turn == chess.WHITE:
            agent_white.remember(state, move, 0, next_state, done)
        else:
            agent_black.remember(state, move, 0, next_state, done)

        # Fim de jogo?
        if game.is_over():
            game.finalize()

        # Desenhar
        status = f"Turno: {'Brancas' if game.board.turn else 'Pretas'} | Movimento #{game.move_count}"
        gui.draw(game.board, game, status)

        # Treinar modelos periodicamente
        if game.move_count % 5 == 0:
            agent_white.replay()
            agent_black.replay()

    # Salvar ao sair
    agent_white.save(ANA_MODEL_PATH)
    agent_black.save(PEDRO_MODEL_PATH)
    gui.close()
    logger.info("👋 Encerrado.")


# ═══════════════════════════════════════════════════════════════
#  PLAY (Humano vs IA)
# ═══════════════════════════════════════════════════════════════
def play_mode(args):
    """Modo jogar: Humano vs IA."""
    from src.gui import ChessGUI

    human_color = chess.WHITE if args.color.lower() == 'white' else chess.BLACK
    ai_color = chess.BLACK if human_color == chess.WHITE else chess.WHITE
    color_name = "Brancas" if human_color == chess.WHITE else "Pretas"

    logger.info("🎮 Modo JOGAR: Humano (%s) vs IA (%d simulações)",
                 color_name, args.simulations)

    os.environ['SDL_VIDEO_CENTERED'] = '1'

    ai_agent = DQNAgent("IA")
    ai_agent.load(ANA_MODEL_PATH if ai_color == chess.WHITE else PEDRO_MODEL_PATH)

    gui = ChessGUI(human_color=human_color)
    game = GameState()
    paused = False
    waiting_for_human = True
    human_move_uci = None

    while gui.running:
        event = gui.handle_events()

        if event == 'quit':
            break
        elif event == 'reset':
            game.reset()
            waiting_for_human = (human_color == chess.WHITE)
            human_move_uci = None
            continue
        elif event == 'toggle_pause':
            paused = not paused
            continue

        if paused:
            gui.draw(game.board, game, status_text="⏸️  Pausado")
            continue

        if game.is_over():
            game.finalize()
            gui.draw(game.board, game, status_text="Jogo encerrado. Pressione R para reiniciar")
            continue

        # ── Humano ──
        if game.board.turn == human_color:
            if event and event not in ('reset', 'toggle_pause', 'quit'):
                human_move_uci = event
                waiting_for_human = False

            if not waiting_for_human and human_move_uci:
                try:
                    move = chess.Move.from_uci(human_move_uci)
                    if move in game.board.legal_moves:
                        game.board.push(move)
                        game.opening_move_count += 1
                        gui.last_move = move
                        waiting_for_human = True
                        human_move_uci = None
                    else:
                        human_move_uci = None
                        waiting_for_human = True
                except (ValueError, AttributeError):
                    pass

            gui.draw(game.board, game, status_text=f"🎯 Sua vez ({color_name})")
            continue

        # ── IA ──
        if game.board.turn == ai_color:
            move = mcts(game.board, args.simulations)
            if move is None:
                break
            game.board.push(move)
            gui.last_move = move
            gui.draw(game.board, game, status_text="🤖 IA pensou...")

        if game.is_over():
            game.finalize()

    ai_agent.save(ANA_MODEL_PATH if ai_color == chess.WHITE else PEDRO_MODEL_PATH)
    gui.close()
    logger.info("👋 Até a próxima partida!")


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="XadrezIA - Chess AI with MCTS + Deep Q-Learning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  %(prog)s --mode train --simulations 500 --games 100
  %(prog)s --mode play --color white --simulations 800
  %(prog)s --mode watch --simulations 300
        """,
    )

    parser.add_argument(
        '--mode', '-m',
        choices=['train', 'watch', 'play', 'evaluate'],
        default='watch',
        help='Modo de execução (default: watch)',
    )
    parser.add_argument(
        '--simulations', '-s',
        type=int, default=500,
        help='Número de simulações MCTS por jogada (default: 500)',
    )
    parser.add_argument(
        '--games', '-g',
        type=int, default=50,
        help='Número de jogos para treinamento (default: 50, apenas train)',
    )
    parser.add_argument(
        '--color', '-c',
        choices=['white', 'black'],
        default='white',
        help='Sua cor no modo play (default: white)',
    )
    parser.add_argument(
        '--save-interval',
        type=int, default=10,
        help='Salvar modelos a cada N jogos (default: 10)',
    )
    parser.add_argument(
        '--info',
        action='store_true',
        help='Mostrar informações do sistema',
    )

    args = parser.parse_args()

    if args.info:
        print_system_info()
        return

    # Roteamento
    modes = {
        'train': train_mode,
        'watch': watch_mode,
        'play': play_mode,
        'evaluate': watch_mode,  # evaluate é igual a watch sem treino
    }

    logger.info("[XadrezIA] Iniciado (modo: %s)", args.mode)
    if args.mode == 'train':
        logger.info("  Jogos: %d | Simulacoes: %d | Save a cada: %d",
                     args.games, args.simulations, args.save_interval)
    else:
        logger.info("  Simulacoes: %d", args.simulations)

    try:
        modes[args.mode](args)
    except KeyboardInterrupt:
        logger.info("[XadrezIA] Interrompido pelo usuario.")
    except Exception as e:
        logger.exception("[XadrezIA] Erro fatal: %s", e)
        sys.exit(1)


if __name__ == '__main__':
    main()
