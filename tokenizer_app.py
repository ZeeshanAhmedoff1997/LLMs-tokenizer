import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
from transformers import AutoTokenizer
import threading
import json

class TokenizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Text Tokenizer App")
        self.root.geometry("1000x700")
        self.root.configure(bg='#f0f0f0')
        
        # Available models
        self.models = {
            "BERT Base": "bert-base-uncased",
            "GPT-2": "gpt2",
            "RoBERTa Base": "roberta-base",
            "DistilBERT": "distilbert-base-uncased",
            "T5 Small": "t5-small",
            "ALBERT Base": "albert-base-v2",
            "XLNet Base": "xlnet-base-cased",
            "DeBERTa Base": "microsoft/deberta-base"
        }
        
        self.current_tokenizer = None
        self.setup_ui()
        
    def setup_ui(self):
        # Main frame
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title
        title_label = tk.Label(main_frame, text="Text Tokenizer", 
                              font=('Arial', 20, 'bold'), 
                              bg='#f0f0f0', fg='#333333')
        title_label.pack(pady=(0, 20))
        
        # Top frame for model selection and input
        top_frame = tk.Frame(main_frame, bg='#f0f0f0')
        top_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Model selection frame
        model_frame = tk.Frame(top_frame, bg='#f0f0f0')
        model_frame.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(model_frame, text="Select Model:", 
                font=('Arial', 12, 'bold'), 
                bg='#f0f0f0', fg='#333333').pack(side=tk.LEFT, padx=(0, 10))
        
        self.model_var = tk.StringVar(value="BERT Base")
        self.model_dropdown = ttk.Combobox(model_frame, textvariable=self.model_var,
                                          values=list(self.models.keys()),
                                          state="readonly", width=20)
        self.model_dropdown.pack(side=tk.LEFT, padx=(0, 10))
        self.model_dropdown.bind('<<ComboboxSelected>>', self.on_model_change)
        
        # Load model button
        self.load_button = tk.Button(model_frame, text="Load Model",
                                    command=self.load_model,
                                    bg='#4CAF50', fg='white',
                                    font=('Arial', 10, 'bold'),
                                    relief=tk.FLAT, padx=20)
        self.load_button.pack(side=tk.LEFT, padx=(0, 10))
        
        # Status label
        self.status_label = tk.Label(model_frame, text="No model loaded",
                                    font=('Arial', 10), 
                                    bg='#f0f0f0', fg='#666666')
        self.status_label.pack(side=tk.LEFT)
        
        # Input frame
        input_frame = tk.Frame(top_frame, bg='#f0f0f0')
        input_frame.pack(fill=tk.X, pady=(10, 0))
        
        tk.Label(input_frame, text="Enter Text to Tokenize:", 
                font=('Arial', 12, 'bold'), 
                bg='#f0f0f0', fg='#333333').pack(anchor=tk.W)
        
        self.input_text = scrolledtext.ScrolledText(input_frame, height=6, 
                                                   font=('Arial', 11),
                                                   wrap=tk.WORD)
        self.input_text.pack(fill=tk.X, pady=(5, 10))
        
        # Tokenize button
        self.tokenize_button = tk.Button(input_frame, text="Tokenize Text",
                                        command=self.tokenize_text,
                                        bg='#2196F3', fg='white',
                                        font=('Arial', 12, 'bold'),
                                        relief=tk.FLAT, padx=30, pady=10,
                                        state=tk.DISABLED)
        self.tokenize_button.pack(pady=(0, 10))
        
        # Results frame
        results_frame = tk.Frame(main_frame, bg='#f0f0f0')
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left panel for tokenized results
        left_panel = tk.Frame(results_frame, bg='#ffffff', relief=tk.RAISED, bd=1)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        # Token count frame
        count_frame = tk.Frame(left_panel, bg='#ffffff')
        count_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(count_frame, text="Token Count:", 
                font=('Arial', 12, 'bold'), 
                bg='#ffffff', fg='#333333').pack(side=tk.LEFT)
        
        self.token_count_label = tk.Label(count_frame, text="0", 
                                         font=('Arial', 12, 'bold'), 
                                         bg='#ffffff', fg='#2196F3')
        self.token_count_label.pack(side=tk.LEFT, padx=(10, 0))
        
        # Tokenized text display
        tk.Label(left_panel, text="Tokenized Text:", 
                font=('Arial', 12, 'bold'), 
                bg='#ffffff', fg='#333333').pack(anchor=tk.W, padx=10, pady=(0, 5))
        
        self.tokens_display = scrolledtext.ScrolledText(left_panel, height=15,
                                                       font=('Courier', 10),
                                                       wrap=tk.WORD,
                                                       bg='#f8f8f8')
        self.tokens_display.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        
        # Right panel for token IDs
        right_panel = tk.Frame(results_frame, bg='#ffffff', relief=tk.RAISED, bd=1)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        tk.Label(right_panel, text="Token IDs:", 
                font=('Arial', 12, 'bold'), 
                bg='#ffffff', fg='#333333').pack(anchor=tk.W, padx=10, pady=10)
        
        self.token_ids_display = scrolledtext.ScrolledText(right_panel, height=15,
                                                          font=('Courier', 10),
                                                          wrap=tk.WORD,
                                                          bg='#f8f8f8')
        self.token_ids_display.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        
        # Load default model
        self.load_model()
    
    def on_model_change(self, event=None):
        self.status_label.config(text="Model changed - click Load Model")
        self.tokenize_button.config(state=tk.DISABLED)
    
    def load_model(self):
        def load_in_thread():
            try:
                self.root.after(0, lambda: self.status_label.config(text="Loading model..."))
                self.root.after(0, lambda: self.load_button.config(state=tk.DISABLED))
                
                selected_model = self.models[self.model_var.get()]
                self.current_tokenizer = AutoTokenizer.from_pretrained(selected_model)
                
                # Add pad_token if it doesn't exist
                if self.current_tokenizer.pad_token is None:
                    self.current_tokenizer.pad_token = self.current_tokenizer.eos_token
                
                model_name = self.model_var.get()
                status_text = "Model loaded: " + model_name
                
                self.root.after(0, lambda: self.status_label.config(text=status_text))
                self.root.after(0, lambda: self.load_button.config(state=tk.NORMAL))
                self.root.after(0, lambda: self.tokenize_button.config(state=tk.NORMAL))
                
            except Exception as e:
                error_msg = "Failed to load model: " + str(e)
                self.root.after(0, lambda: messagebox.showerror("Error", error_msg))
                self.root.after(0, lambda: self.status_label.config(text="Failed to load model"))
                self.root.after(0, lambda: self.load_button.config(state=tk.NORMAL))
        
        threading.Thread(target=load_in_thread, daemon=True).start()
    
    def tokenize_text(self):
        if not self.current_tokenizer:
            messagebox.showwarning("Warning", "Please load a model first!")
            return
        
        text = self.input_text.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("Warning", "Please enter some text to tokenize!")
            return
        
        try:
            # Tokenize the text
            tokens = self.current_tokenizer.tokenize(text)
            token_ids = self.current_tokenizer.encode(text)
            
            # Update token count
            self.token_count_label.config(text=str(len(tokens)))
            
            # Display tokens
            self.tokens_display.delete("1.0", tk.END)
            tokens_formatted = json.dumps(tokens, indent=2, ensure_ascii=False)
            self.tokens_display.insert("1.0", tokens_formatted)
            
            # Display token IDs
            self.token_ids_display.delete("1.0", tk.END)
            ids_formatted = json.dumps(token_ids, indent=2)
            self.token_ids_display.insert("1.0", ids_formatted)
            
        except Exception as e:
            error_msg = "Failed to tokenize text: " + str(e)
            messagebox.showerror("Error", error_msg)

def main():
    root = tk.Tk()
    app = TokenizerApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()