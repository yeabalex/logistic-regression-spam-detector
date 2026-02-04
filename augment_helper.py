import pandas as pd
import numpy as np
import nltk
from nltk.corpus import wordnet
import random
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split # Used if we were splitting from scratch, but we have indices

nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('averaged_perceptron_tagger')
nltk.download('punkt')
nltk.download('punkt_tab')

def get_synonyms(word):
    synonyms = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonym = lemma.name().replace("_", " ").replace("-", " ").lower()
            synonym = "".join([char for char in synonym if char in ' abcdefghijklmnopqrstuvwxyz'])
            synonyms.add(synonym) 
    if word in synonyms:
        synonyms.remove(word)
    return list(synonyms)

def synonym_replacement(sentence, n=1):
    words = sentence.split()
    new_words = words.copy()
    random_word_list = list(set([word for word in words if word not in nltk.corpus.stopwords.words('english')]))
    random.shuffle(random_word_list)
    num_replaced = 0
    for random_word in random_word_list:
        synonyms = get_synonyms(random_word)
        if len(synonyms) >= 1:
            synonym = random.choice(list(synonyms))
            new_words = [synonym if word == random_word else word for word in new_words]
            num_replaced += 1
        if num_replaced >= n:
            break

    sentence = ' '.join(new_words)
    return sentence

def augment_data(X_train_original, Y_train_original, samples_to_generate=500):
    print(f"Generating {samples_to_generate} augmented samples...")
    
    # Needs to be a list/series for easy iteration
    # Since X_train_original is currently a pandas Series (saved earlier in preprocess? Wait, I saved features)
    # Ah, I saved the *vectorized* features in preprocess_data.py. I can't augment vectorized features easily.
    # I need the raw text.
    # I should modify preprocess_data.py to save the raw text split indices or the raw text itself!
    return None, None

if __name__ == "__main__":
    pass
