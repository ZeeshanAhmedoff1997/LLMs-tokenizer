# Text Tokenizer App

A Python GUI application for tokenizing text using various pre-trained models from Hugging Face's transformers library.

## Features

- **Multiple Model Support**: Choose from popular tokenizer models including BERT, GPT-2, RoBERTa, DistilBERT, T5, ALBERT, XLNet, and DeBERTa
- **Real-time Tokenization**: Enter text and get immediate tokenization results
- **Dual Display**: View both tokenized text and token IDs side by side
- **Token Count**: See the exact number of tokens generated
- **User-friendly GUI**: Clean and intuitive interface built with tkinter

## Installation

1. Clone or download this repository
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

1. Run the application:

```bash
python tokenizer_app.py
```

2. Select a tokenizer model from the dropdown menu
3. Click "Load Model" to initialize the selected tokenizer
4. Enter your text in the input area
5. Click "Tokenize Text" to see the results

## Available Models

- **BERT Base**: General-purpose bidirectional encoder
- **GPT-2**: Generative pre-trained transformer
- **RoBERTa Base**: Robustly optimized BERT pretraining approach
- **DistilBERT**: Distilled version of BERT
- **T5 Small**: Text-to-text transfer transformer
- **ALBERT Base**: A lite BERT for self-supervised learning
- **XLNet Base**: Generalized autoregressive pretraining
- **DeBERTa Base**: Decoding-enhanced BERT with disentangled attention

## Requirements

- Python 3.7+
- transformers>=4.21.0
- torch>=1.12.0
- tokenizers>=0.13.0
- tkinter (usually included with Python)

## Interface Layout

- **Top Section**: Model selection dropdown and load button
- **Middle Section**: Text input area and tokenize button
- **Bottom Section**: 
  - Left panel: Tokenized text display with token count
  - Right panel: Token IDs display

## Notes

- The first time you load a model, it will be downloaded from Hugging Face (requires internet connection)
- Models are cached locally after the first download
- The application runs model loading in a separate thread to prevent GUI freezing