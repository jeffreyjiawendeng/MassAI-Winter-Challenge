import pandas as pd
import html
import unicodedata
import os

def load_data(train_path, test_path):
    """
    Load training and testing data from CSV files.
    
    :param train_path: Path to the training data CSV file.
    :param test_path: Path to the testing data CSV file.
    :return: A tuple containing the training and testing DataFrames.
    """
    train = pd.read_csv(train_path, 
                        header=0, 
                        dtype={"id": str, "label": int, "msg_content": str})
    test = pd.read_csv(test_path, 
                       header=0, 
                       dtype={"id": str, "msg_content": str})
    return train, test

def normalize_text(text):
    """
    Normalize text.
    
    :param text: Raw input string.
    :return: Normalized string.
    """
    if pd.isna(text):
        return ""
    
    text = str(text)
    text = html.unescape(text) # Unescape HTML Entities
    text = unicodedata.normalize("NFKC", text) # Normalize Unicode Characters by Normal Form KC
    return text

def create_submission(id, label, filename="submission.csv"):
    """
    Create a submission CSV file.
    
    :param id: Array-like of IDs corresponding to the predicted labels.
    :param label: Array-like of predicted labels.
    :param filename: Name of the output CSV file.
    """
    output_dir = "../output"
    path = os.path.join(output_dir, filename)
    submission = pd.DataFrame({"id": id, "label": label})
    submission.to_csv(path, index=False)
