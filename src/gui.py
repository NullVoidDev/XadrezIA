"""
Interface gráfica Pygame para o XadrezIA.
Suporta modos: Humano vs IA, IA vs IA.
"""
import logging
import os

import chess
import pygame

from src.config import (
    WHITE, BLACK, LIGHT_BROWN, DARK_BROWN, GRAY, HIGHLIGHT,
    SQUARE_SIZE, FPS_LIMIT, PIECE_IMAGES,
)

logger = logging.getLogger(__name__)

WINDOW_WIDTH = SQUARE_SIZE * 8 + 40
WINDOW_HEIGHT = SQUARE_SIZE * 8 + 100
INFO_PANEL_HEIGHT = 60


def load_piece_images() -> dict:
    """Carrega as imagens das peças."""
    images = {}
    for symbol, path in PIECE_IMAGES.items():
        if os.path.exists(path):
            img = pygame.image.load(path)
            img = pygame.transform.scale(img, (SQUARE_SIZE, SQUARE_SIZE))
            images[symbol] = img
        else:
            logger.warning(f"[WARN] Imagem nao encontrada: {path}")
    return images


class ChessGUI:
    """Interface gráfica do jogo de xadrez."""

    def __init__(self, human_color: chess.Color | None = None):
        """
        Args:
            human_color: None = IA vs IA, chess.WHITE ou chess.BLACK = Humano vs IA
        """
        pygame.init()
        self.screen = pygame.display.set_mode(
            (WINDOW_WIDTH, WINDOW_HEIGHT), pygame.RESIZABLE
        )
        pygame.display.set_caption('XadrezIA - Chess AI')
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 28)
        self.font_small = pygame.font.Font(None, 22)
        self.font_title = pygame.font.Font(None, 36)
        self.running = True

        self.human_color = human_color
        self.piece_images = load_piece_images()
        self.selected_square = None
        self.legal_moves_highlight = []
        self.last_move = None

    def handle_events(self, board=None) -> str | None:
        """
        Processa eventos do Pygame.
        Retorna 'quit' se o usuário fechou a janela,
        'reset' para reiniciar, 'toggle_pause' para pausar,
        ou uma jogada humana como string UCI.
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return 'quit'

            if event.type == pygame.VIDEORESIZE:
                self.screen = pygame.display.set_mode(
                    (event.w, event.h), pygame.RESIZABLE
                )

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                    return 'quit'
                if event.key == pygame.K_r:
                    return 'reset'
                if event.key == pygame.K_SPACE:
                    return 'toggle_pause'

            if event.type == pygame.MOUSEBUTTONDOWN and self.human_color is not None:
                return self._handle_click(event.pos, board)

        return None

    def _handle_click(self, pos, board) -> str | None:
        """Processa clique do mouse para movimento humano."""
        if board is None:
            return None

        offset_x = (self.screen.get_width() - SQUARE_SIZE * 8) // 2
        offset_y = (self.screen.get_height() - SQUARE_SIZE * 8 - INFO_PANEL_HEIGHT) // 2

        col = (pos[0] - offset_x) // SQUARE_SIZE
        row = (pos[1] - offset_y) // SQUARE_SIZE

        if not (0 <= col < 8 and 0 <= row < 8):
            return None

        square = chess.square(col, 7 - row)

        if self.selected_square is None:
            # Selecionar peça
            piece = board.piece_at(square)
            if piece and piece.color == self.human_color:
                self.selected_square = square
                self.legal_moves_highlight = [
                    m.to_square for m in board.legal_moves
                    if m.from_square == square
                ]
            return None
        else:
            # Tentar mover
            move = chess.Move(self.selected_square, square)

            # Verificar promoção (sempre promove para rainha)
            piece = board.piece_at(self.selected_square)
            if piece and piece.piece_type == chess.PAWN:
                rank = chess.square_rank(square)
                if rank == 0 or rank == 7:
                    move = chess.Move(self.selected_square, square, promotion=chess.QUEEN)

            if move in board.legal_moves:
                self.selected_square = None
                self.legal_moves_highlight = []
                return move.uci()

            # Se clicou em outra peça própria, reseleciona
            clicked_piece = board.piece_at(square)
            if clicked_piece and clicked_piece.color == self.human_color:
                self.selected_square = square
                self.legal_moves_highlight = [
                    m.to_square for m in board.legal_moves
                    if m.from_square == square
                ]
                return None

            self.selected_square = None
            self.legal_moves_highlight = []
            return None

    def draw(self, board, game_state, status_text=""):
        """Desenha tudo na tela."""
        screen_width = self.screen.get_width()
        screen_height = self.screen.get_height()

        # Fundo escuro
        self.screen.fill((30, 30, 35))

        # Calcular offset para centralizar o tabuleiro
        board_pixels = SQUARE_SIZE * 8
        offset_x = (screen_width - board_pixels) // 2
        offset_y = (screen_height - board_pixels - INFO_PANEL_HEIGHT) // 2

        # ── Desenhar tabuleiro ──
        for row in range(8):
            for col in range(8):
                rect = pygame.Rect(
                    offset_x + col * SQUARE_SIZE,
                    offset_y + row * SQUARE_SIZE,
                    SQUARE_SIZE, SQUARE_SIZE,
                )
                color = LIGHT_BROWN if (row + col) % 2 == 0 else DARK_BROWN
                pygame.draw.rect(self.screen, color, rect)

        # ── Destacar último movimento ──
        if self.last_move:
            for sq in [self.last_move.from_square, self.last_move.to_square]:
                col = chess.square_file(sq)
                row = 7 - chess.square_rank(sq)
                highlight = pygame.Surface((SQUARE_SIZE, SQUARE_SIZE))
                highlight.set_alpha(80)
                highlight.fill((255, 255, 100))
                self.screen.blit(
                    highlight,
                    (offset_x + col * SQUARE_SIZE, offset_y + row * SQUARE_SIZE),
                )

        # ── Destacar casa selecionada ──
        if self.selected_square is not None:
            col = chess.square_file(self.selected_square)
            row = 7 - chess.square_rank(self.selected_square)
            sel = pygame.Surface((SQUARE_SIZE, SQUARE_SIZE))
            sel.set_alpha(100)
            sel.fill((100, 255, 100))
            self.screen.blit(
                sel,
                (offset_x + col * SQUARE_SIZE, offset_y + row * SQUARE_SIZE),
            )

        # ── Destacar movimentos legais ──
        for target_sq in self.legal_moves_highlight:
            col = chess.square_file(target_sq)
            row = 7 - chess.square_rank(target_sq)
            center = (
                offset_x + col * SQUARE_SIZE + SQUARE_SIZE // 2,
                offset_y + row * SQUARE_SIZE + SQUARE_SIZE // 2,
            )
            pygame.draw.circle(self.screen, (50, 200, 50), center, 10, 3)

        # ── Desenhar peças ──
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                symbol = piece.symbol()
                if symbol in self.piece_images:
                    col = chess.square_file(square)
                    row = 7 - chess.square_rank(square)
                    self.screen.blit(
                        self.piece_images[symbol],
                        (offset_x + col * SQUARE_SIZE, offset_y + row * SQUARE_SIZE),
                    )

        # ── Legenda ──
        if self.human_color is not None:
            color_text = "Brancas" if self.human_color == chess.WHITE else "Pretas"
            label = self.font.render(
                f"[HUMANO] Voce joga com as {color_text}  [ESC] Sair  [R] Resetar",
                True, (200, 200, 200),
            )
        else:
            label = self.font.render(
                "[IA] IA vs IA  [ESC] Sair  [R] Resetar  [ESPACO] Pausar",
                True, (200, 200, 200),
            )
        self.screen.blit(label, (20, screen_height - INFO_PANEL_HEIGHT + 10))

        # ── Status ──
        if status_text:
            status = self.font_small.render(status_text, True, GRAY)
            self.screen.blit(status, (20, screen_height - 30))

        # ── Vencedor ──
        if game_state and game_state.winner:
            win_text = self.font_title.render(
                f"[VITORIA] {game_state.winner} - {game_state.winner_points:.0f} pts",
                True, (255, 215, 0),
            )
            win_rect = win_text.get_rect(center=(screen_width // 2, 25))
            self.screen.blit(win_text, win_rect)

        pygame.display.flip()
        self.clock.tick(FPS_LIMIT)

    def close(self):
        """Fecha a janela Pygame."""
        pygame.quit()
