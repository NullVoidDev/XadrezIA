"""
Configurações centrais do XadrezIA.
Compatível com Linux, Windows e macOS.
"""
import os
import sys
import platform

# ─── Diretórios ───────────────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
ASSETS_DIR = os.path.join(PROJECT_DIR, "assets")
MODELS_DIR = os.path.join(PROJECT_DIR, "models")

# Criar diretórios se não existirem
os.makedirs(MODELS_DIR, exist_ok=True)

# ─── Assets ────────────────────────────────────────────────────
PIECE_IMAGES = {
    'r': os.path.join(ASSETS_DIR, 'black_rook.png'),
    'n': os.path.join(ASSETS_DIR, 'black_knight.png'),
    'b': os.path.join(ASSETS_DIR, 'black_bishop.png'),
    'q': os.path.join(ASSETS_DIR, 'black_queen.png'),
    'k': os.path.join(ASSETS_DIR, 'black_king.png'),
    'p': os.path.join(ASSETS_DIR, 'black_pawn.png'),
    'R': os.path.join(ASSETS_DIR, 'white_rook.png'),
    'N': os.path.join(ASSETS_DIR, 'white_knight.png'),
    'B': os.path.join(ASSETS_DIR, 'white_bishop.png'),
    'Q': os.path.join(ASSETS_DIR, 'white_queen.png'),
    'K': os.path.join(ASSETS_DIR, 'white_king.png'),
    'P': os.path.join(ASSETS_DIR, 'white_pawn.png'),
}

# ─── Modelos ───────────────────────────────────────────────────
ANA_MODEL_PATH = os.path.join(MODELS_DIR, 'ana_model.keras')
PEDRO_MODEL_PATH = os.path.join(MODELS_DIR, 'pedro_model.keras')
ANA_MODEL_LEGACY = os.path.join(MODELS_DIR, 'ana_model.h5')
PEDRO_MODEL_LEGACY = os.path.join(MODELS_DIR, 'pedro_model.h5')

# ─── Cores ─────────────────────────────────────────────────────
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
LIGHT_BROWN = (240, 217, 181)
DARK_BROWN = (181, 136, 99)
GRAY = (169, 169, 169)
HIGHLIGHT = (50, 200, 50)     # Verde para destaque
LAST_MOVE_COLOR = (200, 200, 80, 100)  # Amarelo semi-transparente

# ─── DQN Hyperparameters ──────────────────────────────────────
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.995
MEMORY_SIZE = 5000
BATCH_SIZE = 64
TRAIN_START = 1000
LEARNING_RATE = 0.001
HIDDEN_LAYERS = [512, 512, 512]
INPUT_SIZE = 768  # 64 casas × 12 tipos de peça

# ─── Reward System ─────────────────────────────────────────────
REWARD_CHECKMATE = 100
REWARD_CHECK = 10
REWARD_CAPTURE = 5
REWARD_MOVE = 1
REWARD_CENTER_CONTROL = 2
REWARD_PENALTY_REPETITION = -5
REWARD_DRAW_PENALTY = -50
REWARD_WIN_BONUS = 200

# ─── MCTS ──────────────────────────────────────────────────────
MCTS_EXPLORATION_WEIGHT = 1.0

# ─── Screen / GUI ──────────────────────────────────────────────
SQUARE_SIZE = 80
FPS_LIMIT = 30

# ─── Training ──────────────────────────────────────────────────
MAX_REPETITIVE_MOVES = 10

# ─── Sistema ───────────────────────────────────────────────────
SYSTEM = platform.system()  # 'Linux', 'Windows', 'Darwin'
IS_WINDOWS = SYSTEM == 'Windows'


def print_system_info():
    """Exibe informações do sistema para debug."""
    print(f"⚙️  Sistema: {SYSTEM} ({platform.machine()})")
    print(f"🐍 Python: {sys.version}")
    print(f"📁 Projeto: {PROJECT_DIR}")
    print(f"🖼️  Assets: {ASSETS_DIR}")
    print(f"🧠 Modelos: {MODELS_DIR}")
