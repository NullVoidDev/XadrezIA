"""
Agente DQN (Deep Q-Network) para XadrezIA.
Usa TensorFlow/Keras com formato .keras (nativo).
"""  # noqa: D205
import os
import random
import logging
from collections import deque

import numpy as np
import tensorflow as tf

from src.config import (
    INPUT_SIZE, HIDDEN_LAYERS, LEARNING_RATE, GAMMA,
    EPSILON_START, EPSILON_MIN, EPSILON_DECAY,
    MEMORY_SIZE, BATCH_SIZE, TRAIN_START,
    ANA_MODEL_PATH, PEDRO_MODEL_PATH,
    ANA_MODEL_LEGACY, PEDRO_MODEL_LEGACY,
)

logger = logging.getLogger(__name__)


@tf.keras.utils.register_keras_serializable()
def custom_mse(y_true, y_pred):
    """MSE loss registrada para carregamento do modelo."""
    return tf.keras.losses.MeanSquaredError()(y_true, y_pred)


class DQNAgent:
    """Agente de Deep Q-Learning para jogar xadrez."""

    def __init__(self, name: str = "agent"):
        self.name = name
        self.model = self._create_model()
        self.target_model = self._create_model()
        self._update_target_model()

        self.memory = deque(maxlen=MEMORY_SIZE)
        self.gamma = GAMMA
        self.epsilon = EPSILON_START
        self.epsilon_min = EPSILON_MIN
        self.epsilon_decay = EPSILON_DECAY
        self.batch_size = BATCH_SIZE
        self.train_start = TRAIN_START
        self.training_steps = 0

    def _create_model(self) -> tf.keras.Model:
        """Cria a rede neural do agente."""
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(INPUT_SIZE,)),
            tf.keras.layers.Dense(HIDDEN_LAYERS[0], activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dense(HIDDEN_LAYERS[1], activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dense(HIDDEN_LAYERS[2], activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(1, activation='linear'),
        ])
        model.compile(
            loss=custom_mse,
            optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        )
        return model

    def _update_target_model(self):
        """Copia pesos do modelo principal para o target."""
        self.target_model.set_weights(self.model.get_weights())

    def remember(self, state, action, reward, next_state, done):
        """Armazena experiência na memória."""
        self.memory.append((state, action, reward, next_state, done))

    def act(self, board, legal_moves):
        """
        Escolhe um movimento usando política epsilon-greedy.
        Usa o modelo DQN para avaliar cada movimento legal.
        """
        if np.random.rand() <= self.epsilon:
            return random.choice(legal_moves)

        best_move = None
        best_value = -float('inf')
        for move in legal_moves:
            next_board = board.copy()
            next_board.push(move)
            state_input = board_to_input(next_board)
            q_value = self.model.predict(state_input.reshape(1, -1), verbose=0)[0][0]
            if q_value > best_value:
                best_value = q_value
                best_move = move
        return best_move if best_move else random.choice(legal_moves)

    def replay(self):
        """Treina o modelo com um minibatch da memória."""
        if len(self.memory) < self.train_start:
            return

        minibatch = random.sample(self.memory, self.batch_size)
        states = []
        targets = []

        for state, _action, reward, next_state, done in minibatch:
            target = reward
            if not done:
                target = reward + self.gamma * np.amax(
                    self.target_model.predict(next_state.reshape(1, -1), verbose=0)[0]
                )
            target_f = self.model.predict(state.reshape(1, -1), verbose=0)
            target_f[0][0] = target
            states.append(state.reshape(1, -1))
            targets.append(target_f)

        if states:
            X = np.vstack(states)
            y = np.vstack(targets)
            self.model.fit(X, y, epochs=1, verbose=0)

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        self.training_steps += 1

        # Atualiza target network a cada 10 treinos
        if self.training_steps % 10 == 0:
            self._update_target_model()

    def save(self, filepath: str):
        """Salva o modelo no formato .keras."""
        os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
        self.model.save(filepath)
        logger.info(f"💾 Modelo salvo: {filepath} (epsilon=%.4f)", self.epsilon)

    def load(self, filepath: str):
        """Carrega o modelo. Tenta .keras primeiro, depois .h5 legado."""
        legacy_path = filepath.replace('.keras', '.h5')
        actual_path = None

        if os.path.exists(filepath):
            actual_path = filepath
        elif os.path.exists(legacy_path):
            actual_path = legacy_path
            logger.warning(f"⚠️  Usando formato legado .h5: {legacy_path}")

        if actual_path and os.path.exists(actual_path):
            self.model = tf.keras.models.load_model(
                actual_path,
                custom_objects={'custom_mse': custom_mse},
            )
            self.target_model = tf.keras.models.load_model(
                actual_path,
                custom_objects={'custom_mse': custom_mse},
            )
            self.model.compile(
                loss=custom_mse,
                optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            )
            self.target_model.compile(
                loss=custom_mse,
                optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            )
            logger.info(f"✅ Modelo carregado: {actual_path}")
            return True
        else:
            logger.info(f"🆕 Nenhum modelo encontrado em {filepath}, iniciando novo")
            return False

    def get_epsilon(self) -> float:
        """Retorna epsilon atual (taxa de exploração)."""
        return self.epsilon


def board_to_input(board) -> np.ndarray:
    """
    Converte o tabuleiro em um array numérico para a rede neural.
    64 casas × 12 tipos (6 peças × 2 cores) = 768 features.
    """
    piece_map = board.piece_map()
    input_array = np.zeros((64, 12), dtype=np.int8)
    for square, piece in piece_map.items():
        piece_type = piece.piece_type - 1  # 0-5
        color = 0 if piece.color else 6     # 0 para brancas, 6 para pretas
        input_array[square][piece_type + color] = 1
    return input_array.flatten()
