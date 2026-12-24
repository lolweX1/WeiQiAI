# WeiQi (Go) 19x19 Engine & From-Scratch CNN AI

A complete 19x19 Chinese Weiqi (Go) game engine paired with a custom **Convolutional Neural Network (CNN) policy network** built from scratch in Python using only NumPy.

## Features

### Game Engine (`main.py`)
* **Standard 19x19 Board** with Chinese scoring rules and `7.5` komi.
* **Rule Enforcement:** Automatic capture of zero-liberty groups, suicide prevention, and basic Ko rule checking.
* **Endgame & Scoring:** Automatic territory calculation, basic *seki* (mutual life) detection, manual dead stone removal, and double-pass game ending.
* **CLI Interface:** Play interactively in the terminal using `col row` coordinates (0-indexed) or `pass`.

### Neural Network AI (`WeiAI`)
* **Pure NumPy CNN:** Implements a 4-layer 3x3 convolutional network (`onion`) from scratch using the `im2col` technique to turn board patches into matrix multiplications.
* **Feature Extraction:** Maps the 19x19 board into 64 feature channels per layer with ReLU activations and He weight initialization.
* **Illegal Move Masking:** Uses the game engine's legality rules to set illegal move logits to `-1e9` before applying Softmax, guaranteeing the AI only plays valid moves.
* **Pass Prediction:** Uses global average pooling across the final feature map to compute a dedicated score for passing (index `361` alongside the `361` board intersections).
* **Weight Persistence:** Built-in JSON serialization (`store_matrix`) to save and update network weights.

## Architecture Overview

1. **Input Tokenization (`convert_board_to_token`):** Pads the `19x19` board and extracts `361` overlapping `3x3` patches, resulting in a `(361, 9)` matrix.
2. **Convolutional Layers (`onion` / `complete_onion`):**
   * Layer 1: `(361, 9) @ (9, 64)` → ReLU → `3x3` patch extraction → `(361, 576)`
   * Layers 2–4: `(361, 576) @ (576, 64)` → ReLU → `3x3` patch extraction → `(361, 576)`
3. **Policy Head (`convert_result_to_probability_board`):**
   * Projects the final features into `361` move scores + `1` global pass score.
   * Masks illegal moves using `rules(board, old_board)`.
   * Applies **Softmax** to generate a probability distribution and samples the next move.

## Requirements

* Python 3.8+
* NumPy (`pip install numpy`)

## Usage

### Playing the Game (CLI)
Run the main engine script to play a two-player game in the terminal:
```bash
python main.py