import tkinter as tk
from tkinter import messagebox
from predictor import predict_news


# ----------------------------
# Detect News Function
# ----------------------------

def detect_news():
    news = news_text.get("1.0", tk.END).strip()

    if news == "":
        messagebox.showwarning("Warning", "Please enter some news text.")
        return

    prediction, confidence = predict_news(news)

    result_label.config(text=f"Prediction: {prediction}")

    confidence_label.config(
        text=f"Confidence: {confidence:.2f}%"
    )

    if prediction == "REAL":
        result_label.config(fg="green")
    else:
        result_label.config(fg="red")


# ----------------------------
# Clear Function
# ----------------------------

def clear_text():
    news_text.delete("1.0", tk.END)
    result_label.config(text="")
    confidence_label.config(text="")


# ----------------------------
# Main Window
# ----------------------------

root = tk.Tk()

root.title("AI Fake News Detector")

root.geometry("700x600")

root.configure(bg="#f4f4f4")

root.resizable(False, False)

# ----------------------------
# Heading
# ----------------------------

title = tk.Label(
    root,
    text="AI Fake News Detector",
    font=("Arial", 22, "bold"),
    bg="#f4f4f4",
    fg="#1f3b73"
)

title.pack(pady=15)

# ----------------------------
# Instructions
# ----------------------------

instruction = tk.Label(
    root,
    text="Paste a news article below and click Detect.",
    font=("Arial", 11),
    bg="#f4f4f4"
)

instruction.pack()

# ----------------------------
# Text Box
# ----------------------------

news_text = tk.Text(
    root,
    height=16,
    width=75,
    font=("Arial", 11),
    wrap="word"
)

news_text.pack(pady=15)

# ----------------------------
# Buttons
# ----------------------------

button_frame = tk.Frame(root, bg="#f4f4f4")

button_frame.pack()

detect_button = tk.Button(
    button_frame,
    text="Detect News",
    font=("Arial", 12, "bold"),
    bg="#4CAF50",
    fg="white",
    width=15,
    command=detect_news
)

detect_button.grid(row=0, column=0, padx=10)

clear_button = tk.Button(
    button_frame,
    text="Clear",
    font=("Arial", 12, "bold"),
    bg="#f44336",
    fg="white",
    width=15,
    command=clear_text
)

clear_button.grid(row=0, column=1, padx=10)

# ----------------------------
# Result
# ----------------------------

result_label = tk.Label(
    root,
    text="",
    font=("Arial", 18, "bold"),
    bg="#f4f4f4"
)

result_label.pack(pady=20)

confidence_label = tk.Label(
    root,
    text="",
    font=("Arial", 14),
    bg="#f4f4f4"
)

confidence_label.pack()

# ----------------------------
# Run
# ----------------------------

root.mainloop()