import pandas as pd
import numpy as np
import nltk
from nltk.corpus import wordnet
from nltk.corpus import stopwords
import random
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# Ensure NLTK resources are available
# (They should have been downloaded by previous commands)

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
    if not words:
        return sentence
    
    new_words = words.copy()
    stop_words = set(stopwords.words('english'))
    random_word_list = list(set([word for word in words if word.lower() not in stop_words]))
    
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

def augment_and_save():
    print("Loading original data for augmentation...")
    try:
        df = pd.read_csv('mail_data.csv')
    except FileNotFoundError:
        print("mail_data.csv not found.")
        return

    # Basic Cleaning
    df = df.fillna('')
    df['Message'] = df['Message'].astype(str)
    # Mapping
    df['Category'] = df['Category'].map({'spam': 0, 'ham': 1})
    # Drop bad rows
    df = df.dropna(subset=['Category'])
    df['Category'] = df['Category'].astype(int)

    X = df['Message']
    Y = df['Category']

    # Reproduce Split
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=3)
    
    print(f"Original Training Size: {len(X_train)}")
    
    # Augment
    # Strategy: Augment SPAM messages primarily, or just augment everything?
    # Usually datasets are imbalanced (more Ham than Spam). Augmenting Spam helps.
    # Let's see count.
    train_df = pd.DataFrame({'Message': X_train, 'Category': Y_train})
    spam_df = train_df[train_df['Category'] == 0]
    ham_df = train_df[train_df['Category'] == 1]
    
    print("Counts:")
    print(train_df['Category'].value_counts())
    
    augmented_messages = []
    augmented_categories = []
    
    # Augment Spam (Class 0) to balance/improve recall? Or augment both?
    # Let's augment Spam by 2x (create 1 new for each existing) and Ham by fraction.
    # To be safe and quick, let's just generate 500 random augmentations from the training set irrespective of class (or stratified).
    
    print("Augmenting data (Synonym Replacement)... this may take a moment.")
    
    # Let's target creating ~500 new Spam samples to help recall
    spam_messages = spam_df['Message'].tolist()
    
    # Limit to 500 or length of spam
    num_to_augment = min(len(spam_messages), 600)
    
    for i in range(num_to_augment):
        msg = spam_messages[i]
        # Replace up to 2 words
        new_msg = synonym_replacement(msg, n=2)
        if new_msg != msg:
            augmented_messages.append(new_msg)
            augmented_categories.append(0) # Spam
            
    # Also augment some Ham to keep distribution somewhat stable? 
    # Actually, let's just augment spam to try and improve that specific class performance.
    
    print(f"Generated {len(augmented_messages)} new synthetic samples.")
    
    # Combine
    X_train_aug = pd.concat([X_train, pd.Series(augmented_messages)], ignore_index=True)
    Y_train_aug = pd.concat([Y_train, pd.Series(augmented_categories)], ignore_index=True)
    
    print(f"New Training Size: {len(X_train_aug)}")
    
    # Vectorize
    print("Vectorizing new dataset...")
    feature_extraction = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)
    
    X_train_features = feature_extraction.fit_transform(X_train_aug)
    X_test_features = feature_extraction.transform(X_test)
    
    Y_train_aug = Y_train_aug.astype(int)
    Y_test = Y_test.astype(int)
    
    # Save to 'augmented_data' folder
    output_dir = 'augmented_data'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print(f"Saving augmented artifacts to {output_dir}...")
    joblib.dump(feature_extraction, os.path.join(output_dir, 'vectorizer.pkl'))
    joblib.dump(X_train_features, os.path.join(output_dir, 'X_train_features.pkl'))
    joblib.dump(X_test_features, os.path.join(output_dir, 'X_test_features.pkl'))
    joblib.dump(Y_train_aug, os.path.join(output_dir, 'Y_train.pkl'))
    joblib.dump(Y_test, os.path.join(output_dir, 'Y_test.pkl'))
    
    print("Augmentation & Preprocessing Complete.")

if __name__ == "__main__":
    augment_and_save()
