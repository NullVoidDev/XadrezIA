# ♟️ XadrezIA — Chess AI com Monte Carlo Tree Search + Deep Q-Learning

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**XadrezIA** é um motor de xadrez com Inteligência Artificial que combina **Monte Carlo Tree Search (MCTS)** e **Deep Q-Learning (DQN)** para jogar xadrez. O projeto conta com dois agentes, **Ana** (brancas) e **Pedro** (pretas), que aprendem e evoluem através de partidas contra si mesmos.

> Criado por [Kein Soares](https://github.com/NullVoidDev)

---

## ✨ Funcionalidades

- 🧠 **MCTS + DQN**: Combinação de busca em árvore Monte Carlo com aprendizado por reforço profundo
- 🎮 **Três modos de jogo**:
  - `watch` — IA vs IA com interface gráfica
  - `play` — Humano vs IA
  - `train` — IA vs IA em lote (headless, para treinamento)
- 📖 **Opening Book**: Jogadas iniciais baseadas em aberturas populares
- 💾 **Checkpoints automáticos**: Modelos salvos a cada N jogos
- 🖥️ **Cross-platform**: Funciona em **Linux**, **Windows** e **macOS**
- 🎯 **Sistema de recompensas**: Valoriza capturas, controle do centro, xeque-mate
- 📊 **Logs detalhados**: Acompanhe o progresso do treinamento

---

## 🚀 Instalação

### 1. Clone o repositório

```bash
git clone https://github.com/NullVoidDev/XadrezIA.git
cd XadrezIA
```

### 2. Instale as dependências

```bash
pip install -r requirements.txt
```

> 💡 Recomendado usar um ambiente virtual:
> ```bash
> python -m venv venv
> source venv/bin/activate  # Linux/macOS
> venv\Scripts\activate     # Windows
> pip install -r requirements.txt
> ```

### 3. Execute

```bash
python main.py
```

---

## 🎯 Modos de Uso

### 👀 Assistir IA vs IA (padrão)

```bash
python main.py --mode watch --simulations 500
```

Uma janela será aberta mostrando Ana (brancas) vs Pedro (pretas) em tempo real.

### 🎮 Jogar contra a IA

```bash
# Você joga com as brancas
python main.py --mode play --color white --simulations 800

# Você joga com as pretas
python main.py --mode play --color black --simulations 800
```

### 🧠 Treinar (headless)

```bash
python main.py --mode train --simulations 500 --games 100 --save-interval 10
```

Treina os agentes por 100 partidas sem interface gráfica (mais rápido).

### 📋 Todos os argumentos

| Argumento | Atalho | Padrão | Descrição |
|-----------|--------|--------|-----------|
| `--mode` | `-m` | `watch` | Modo: `train`, `watch`, `play` |
| `--simulations` | `-s` | `500` | Simulações MCTS por jogada |
| `--games` | `-g` | `50` | Nº de jogos (modo train) |
| `--color` | `-c` | `white` | Sua cor (modo play) |
| `--save-interval` | | `10` | Salvar a cada N jogos |
| `--info` | | | Exibir info do sistema |

---

## 🧠 Arquitetura

```
xadrez-ia/
├── main.py                 # Ponto de entrada (CLI)
├── requirements.txt        # Dependências
├── README.md               # Documentação
├── LICENSE                 # Licença MIT
├── assets/                 # Imagens das peças
│   ├── white_*.png
│   └── black_*.png
├── models/                 # Modelos treinados
│   ├── ana_model.keras
│   └── pedro_model.keras
└── src/
    ├── config.py           # Configurações centralizadas
    ├── dqn_agent.py        # Agente DQN (Deep Q-Learning)
    ├── mcts.py             # Monte Carlo Tree Search
    ├── game.py             # Lógica do jogo, reward, opening book
    └── gui.py              # Interface Pygame
```

### Componentes

- **DQN (Deep Q-Network)**: Rede neural com 3 camadas ocultas de 512 neurônios + BatchNormalization + Dropout
- **MCTS (Monte Carlo Tree Search)**: Simula partidas aleatórias em background para explorar o espaço de jogadas
- **Opening Book**: Aberturas populares para as primeiras jogadas (mais variedade e realismo)
- **Sistema de Recompensas**: Checkmate (+300), Xeque (+10), Captura (+5 + valor da peça), Controle do centro (+2)

---

## 📊 Treinamento

Para melhores resultados, execute treinamentos longos:

```bash
# Treinamento overnight (~500 jogos)
python main.py --mode train --simulations 300 --games 500 --save-interval 50

# Treinamento rápido (50 jogos)
python main.py --mode train --simulations 200 --games 50
```

Os modelos evoluem com o tempo — a taxa de exploração (ε) diminui gradualmente de 1.0 para 0.01.

---

## 🎮 Controles (janela do jogo)

| Tecla | Ação |
|-------|------|
| `ESC` | Sair |
| `R` | Resetar partida |
| `ESPAÇO` | Pausar/Continuar (modo IA vs IA) |
| Mouse | Selecionar e mover peças (modo Humano) |

---

## 🔧 Personalização

Todas as configurações estão centralizadas em `src/config.py`:

- `HIDDEN_LAYERS`: Arquitetura da rede neural
- `LEARNING_RATE`: Taxa de aprendizado
- `GAMMA`: Fator de desconto do DQN
- `MEMORY_SIZE`: Tamanho da memória de replay
- `MCTS_EXPLORATION_WEIGHT`: Peso de exploração UCT

---

## 🤝 Contribuindo

Contribuições são bem-vindas! Sinta-se à vontade para abrir issues ou pull requests.

---

## 📝 Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.
