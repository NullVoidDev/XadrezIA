"""
Lógica do jogo de xadrez: estado, reward, opening book.
"""
import logging
import random

import chess

from src.config import (
    REWARD_CHECKMATE, REWARD_CHECK, REWARD_CAPTURE,
    REWARD_MOVE, REWARD_CENTER_CONTROL, REWARD_PENALTY_REPETITION,
    REWARD_DRAW_PENALTY, REWARD_WIN_BONUS, MAX_REPETITIVE_MOVES,
)

logger = logging.getLogger(__name__)

# ── Opening Book (movimentos comuns para primeiras jogadas) ─────
# Formato: FEN -> lista de movimentos UCI
OPENING_BOOK = {
    # Posição inicial -> jogadas de abertura mais comuns
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -": [
        "e2e4", "d2d4", "g1f3", "c2c4", "e2e3", "g2g3", "b1c3", "f2f4",
    ],
    # e4 -> respostas das pretas
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -": [
        "e7e5", "c7c5", "e7e6", "c7c6", "d7d6", "g8f6", "d7d5", "a7a6",
    ],
    # e4 e5 -> respostas das brancas
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -": [
        "g1f3", "b1c3", "f1c4", "d2d4", "f2f4", "d2d3",
    ],
    # d4 -> respostas das pretas
    "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq -": [
        "d7d5", "g8f6", "e7e6", "f7f5", "d7d6", "c7c5", "g7g6", "e7e5",
    ],
    # Nf3 -> respostas das pretas
    "rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R b KQkq -": [
        "g8f6", "d7d5", "c7c5", "e7e6", "d7d6", "g7g6", "b8c6",
    ],
    # c4 -> respostas das pretas
    "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq -": [
        "e7e5", "g8f6", "c7c5", "e7e6", "d7d5", "f7f5",
    ],
    # e4 c5 (Siciliana) -> respostas
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -": [
        "g1f3", "b1c3", "f1c4", "d2d4", "c2c3",
    ],
    # d4 d5 -> respostas
    "rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq -": [
        "c2c4", "b1c3", "g1f3", "e2e3", "c1f4", "e2e4",
    ],
    # e4 e5 Nf3 -> respostas
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq -": [
        "b8c6", "g8f6", "d7d6", "f7f5", "d7d5", "f8c5",
    ],
    # e4 e5 Nf3 Nc6 -> respostas (Ruy Lopez, Italian, Scotch)
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -": [
        "f1b5", "f1c4", "d2d4", "b1c3", "d2d3",
    ],
    # e4 e5 Nf3 Nf6 (Petroff)
    "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -": [
        "f1c4", "d2d4", "b1c3",
    ],
}

# Centro do tabuleiro
CENTER_SQUARES = [chess.D4, chess.D5, chess.E4, chess.E5]


def get_opening_move(board) -> chess.Move | None:
    """
    Retorna um movimento do book de aberturas, se disponível.
    None se o estado atual não estiver no book.
    """
    fen = board.fen()
    # Remove apenas os contadores de meio-movimento e número do turno
    # FEN: "posição turno roque en-passant halfmove fullmove"
    # Mantém posição, turno, roque, en-passant; descarta halfmove e fullmove
    parts = fen.rsplit(' ', 2)  # separa os 2 últimos campos
    board_state_key = parts[0] if len(parts) > 2 else fen

    # Tenta match exato
    if fen in OPENING_BOOK:
        moves = OPENING_BOOK[fen]
        for move_uci in moves:
            try:
                m = chess.Move.from_uci(move_uci)
                if m in board.legal_moves:
                    return m
            except ValueError:
                continue

    # Tenta sem os contadores de movimento
    if board_state_key in OPENING_BOOK:
        moves = OPENING_BOOK[board_state_key]
        for move_uci in moves:
            try:
                m = chess.Move.from_uci(move_uci)
                if m in board.legal_moves:
                    return m
            except ValueError:
                continue

    return None


def calculate_reward(board, move, color, is_repetition=False) -> float:
    """
    Calcula a recompensa para um movimento.

    Args:
        board: Tabuleiro atual (ANTES do movimento)
        move: Movimento sendo avaliado
        color: Cor do jogador (chess.WHITE ou chess.BLACK)
        is_repetition: Se o movimento resulta em repetição

    Returns:
        float: Valor da recompensa
    """
    reward = REWARD_MOVE
    board.push(move)

    if board.is_checkmate():
        reward = REWARD_CHECKMATE + REWARD_WIN_BONUS
    elif board.is_check():
        reward = REWARD_CHECK
    elif board.is_capture(move):
        captured = board.piece_at(move.to_square)
        if captured:
            # Bônus baseado no valor da peça capturada
            value_map = {
                chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
                chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100,
            }
            reward = REWARD_CAPTURE + value_map.get(captured.piece_type, 0)

    # Controle do centro
    if move.to_square in CENTER_SQUARES:
        reward += REWARD_CENTER_CONTROL

    # Penalidade por repetição
    if is_repetition:
        reward += REWARD_PENALTY_REPETITION

    # Penalidade por empate
    if board.is_game_over() and board.is_stalemate():
        reward += REWARD_DRAW_PENALTY
    elif board.is_game_over() and board.result() == '1/2-1/2':
        reward += REWARD_DRAW_PENALTY

    board.pop()
    return reward


class GameState:
    """Mantém o estado completo de uma partida."""

    def __init__(self):
        self.board = chess.Board()
        self.move_count = 0
        self.white_move_count = 0
        self.black_move_count = 0
        self.repetitive_moves = 0
        self.winner = None
        self.winner_points = 0
        self.points = {'white': 0, 'black': 0}
        self.opening_moves = 3  # Quantas jogadas usar do opening book
        self.opening_move_count = 0

    def reset(self):
        """Reseta o jogo para o estado inicial."""
        self.board.reset()
        self.move_count = 0
        self.white_move_count = 0
        self.black_move_count = 0
        self.repetitive_moves = 0
        self.winner = None
        self.winner_points = 0
        self.points = {'white': 0, 'black': 0}
        self.opening_move_count = 0

    def count_pieces(self, color):
        """Conta peças no tabuleiro de uma cor."""
        count = 0
        for square in chess.SQUARES:
            piece = self.board.piece_at(square)
            if piece and piece.color == color:
                count += 1
        return count

    def is_repetitive(self) -> bool:
        """Verifica se a partida está muito repetitiva."""
        return self.board.is_repetition()

    def is_over(self) -> bool:
        """Verifica se o jogo terminou."""
        return self.board.is_game_over()

    def get_result(self) -> str:
        """Retorna o resultado da partida."""
        if self.board.is_game_over():
            return self.board.result()
        return '*'

    def finalize(self):
        """Calcula pontuação final e vencedor."""
        if not self.board.is_game_over():
            return

        result = self.board.result()
        white_pieces = self.count_pieces(chess.WHITE)
        black_pieces = self.count_pieces(chess.BLACK)
        self.points['white'] += white_pieces
        self.points['black'] += black_pieces

        if result == '1-0':
            self.winner = 'Ana (Brancas)'
            self.winner_points = (
                self.points['white'] + max(1, 100 - self.white_move_count)
            )
            logger.info(
                "[VITORIA] %s venceu! Pecas: %d, Movimentos: %d, Pontos: %.1f",
                self.winner, white_pieces, self.white_move_count, self.winner_points,
            )
        elif result == '0-1':
            self.winner = 'Pedro (Pretas)'
            self.winner_points = (
                self.points['black'] + max(1, 100 - self.black_move_count)
            )
            logger.info(
                "[VITORIA] %s venceu! Pecas: %d, Movimentos: %d, Pontos: %.1f",
                self.winner, black_pieces, self.black_move_count, self.winner_points,
            )
        else:
            self.winner = 'Empate'
            self.winner_points = -50
            self.points['white'] -= 25
            self.points['black'] -= 25
            logger.info("[EMPATE] Jogo empatado!")
