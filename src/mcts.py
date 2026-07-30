"""
Monte Carlo Tree Search (MCTS) para XadrezIA.
Usado para simular jogos em background e encontrar os melhores movimentos.
"""
import math
import random
import logging

import numpy as np
import chess

from src.config import MCTS_EXPLORATION_WEIGHT

logger = logging.getLogger(__name__)


class MCTSNode:
    """Nó da árvore MCTS."""

    def __init__(self, board, parent=None, move=None):
        self.board = board.copy()
        self.parent = parent
        self.move = move
        self.visits = 0
        self.wins = 0
        self.children = []

    def is_fully_expanded(self):
        legal = list(self.board.legal_moves)
        return len(self.children) == len(legal)

    def best_child(self, exploration_weight=MCTS_EXPLORATION_WEIGHT):
        """Seleciona o melhor filho usando UCT (Upper Confidence Bound)."""
        log_parent = math.log(self.visits) if self.visits > 0 else 0
        choices_weights = [
            (child.wins / child.visits)
            + exploration_weight * math.sqrt(2 * log_parent / child.visits)
            if child.visits > 0 else float('inf')
            for child in self.children
        ]
        return self.children[int(np.argmax(choices_weights))]

    def __repr__(self):
        return f"MCTSNode(move={self.move}, visits={self.visits}, wins={self.wins})"


def mcts(root_board, num_simulations: int, exploration_weight: float = MCTS_EXPLORATION_WEIGHT):
    """
    Executa Monte Carlo Tree Search e retorna o melhor movimento.

    Args:
        root_board: Estado atual do tabuleiro (chess.Board)
        num_simulations: Número de simulações MCTS
        exploration_weight: Peso de exploração UCT

    Returns:
        chess.Move: Melhor movimento encontrado
    """
    if num_simulations <= 0:
        legal = list(root_board.legal_moves)
        return random.choice(legal) if legal else None

    root = MCTSNode(root_board)

    for _ in range(num_simulations):
        node = root

        # ── 1. SELECT ──
        while node.is_fully_expanded() and node.children:
            node = node.best_child(exploration_weight)

        # ── 2. EXPAND ──
        if not node.is_fully_expanded():
            legal_moves = list(node.board.legal_moves)
            for move in legal_moves:
                if move not in [c.move for c in node.children]:
                    new_board = node.board.copy()
                    new_board.push(move)
                    node.children.append(MCTSNode(new_board, node, move))
                    node = node.children[-1]
                    break

        # ── 3. SIMULATE (rollout aleatório) ──
        sim_board = node.board.copy()
        while not sim_board.is_game_over():
            legal = list(sim_board.legal_moves)
            sim_board.push(random.choice(legal))

        # ── 4. BACKPROPAGATE ──
        result = sim_board.result()
        reward = 1.0 if result == '1-0' else -1.0 if result == '0-1' else 0.0
        while node is not None:
            node.visits += 1
            node.wins += reward
            node = node.parent

    # Retorna o melhor filho (sem peso de exploração)
    best = root.best_child(exploration_weight=0)
    return best.move if best else None
