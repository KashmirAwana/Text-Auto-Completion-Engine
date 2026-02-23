import os
import re
import pickle
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Embedding, LSTM, Dense, Bidirectional
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.models import Sequential, model_from_json
from tensorflow.keras.optimizers import Adam


def remove_emojis_and_special_characters(text):
    emoji_pattern = re.compile("["
                               u"\U0001F600-\U0001F64F"
                               u"\U0001F300-\U0001F5FF"
                               u"\U0001F680-\U0001F6FF"
                               u"\U0001F700-\U0001F77F"
                               u"\U0001F780-\U0001F7FF"
                               u"\U0001F800-\U0001F8FF"
                               u"\U0001F900-\U0001F9FF"
                               u"\U0001FA00-\U0001FA6F"
                               u"\U0001FA70-\U0001FAFF"
                               u"\U00002702-\U000027B0"
                               u"\U000024C2-\U0001F251"
                               "]+", flags=re.UNICODE)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(' +', ' ', text)
    return text


def preprocess_pipeline(data):
    sentences = data.split('\n')
    for i in range(len(sentences)):
        sentences[i] = remove_emojis_and_special_characters(sentences[i])
    sentences = [s.strip() for s in sentences]
    sentences = [s for s in sentences if len(s) > 0]
    tokenized = [s.lower() for s in sentences]
    return tokenized


def build_sequences(tokenized_sentences, oov_token='<oov>'):
    tokenizer = Tokenizer(oov_token=oov_token)
    tokenizer.fit_on_texts(tokenized_sentences)
    total_words = len(tokenizer.word_index) + 1

    input_sequences = []
    for line in tokenized_sentences:
        token_list = tokenizer.texts_to_sequences([line])[0]
        for i in range(1, len(token_list)):
            n_gram_sequence = token_list[: i + 1]
            input_sequences.append(n_gram_sequence)

    max_sequence_len = max([len(x) for x in input_sequences])
    input_sequences = np.array(pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre'))
    X, labels = input_sequences[:, :-1], input_sequences[:, -1]
    ys = tf.keras.utils.to_categorical(labels, num_classes=total_words)
    return tokenizer, total_words, max_sequence_len, X, ys


def build_model(total_words, max_sequence_len, embedding_dim=100, lstm_units=150):
    model = Sequential()
    model.add(Embedding(total_words, embedding_dim, input_length=max_sequence_len - 1))
    model.add(Bidirectional(LSTM(lstm_units)))
    model.add(Dense(total_words, activation='softmax'))
    adam = Adam(learning_rate=0.01)
    model.compile(loss='categorical_crossentropy', optimizer=adam, metrics=['accuracy'])
    return model


def train(data_path='holmes.txt', epochs=50, save_dir='.'):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Input file not found: {data_path}")
    with open(data_path, 'r', encoding='utf-8') as infile:
        data = infile.read()
    data = data[:500000]
    tokenized_sentences = preprocess_pipeline(data)

    tokenizer, total_words, max_sequence_len, X, ys = build_sequences(tokenized_sentences)

    # Simple train/val split
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(X, ys, test_size=0.2, random_state=42)

    model = build_model(total_words, max_sequence_len)
    history = model.fit(X_train, y_train, epochs=epochs, validation_data=(X_val, y_val), verbose=1)

    # Save model architecture and weights
    model_json = model.to_json()
    with open(os.path.join(save_dir, 'lstm_model.json'), 'w', encoding='utf-8') as f:
        f.write(model_json)
    model.save_weights(os.path.join(save_dir, 'lstm_weights.h5'))

    # Save tokenizer and max_sequence_len
    with open(os.path.join(save_dir, 'tokenizer.pkl'), 'wb') as f:
        pickle.dump({'tokenizer': tokenizer, 'max_sequence_len': max_sequence_len}, f)

    print('Training complete. Model and tokenizer saved to', save_dir)
    return model, tokenizer, max_sequence_len


def load_model_and_tokenizer(json_path='lstm_model.json', weights_path='lstm_weights.h5', tokenizer_path='tokenizer.pkl'):
    if not os.path.exists(json_path):
        raise FileNotFoundError(json_path)
    if not os.path.exists(weights_path):
        raise FileNotFoundError(weights_path)
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(tokenizer_path)

    with open(json_path, 'r', encoding='utf-8') as f:
        loaded_model_json = f.read()
    model = model_from_json(loaded_model_json)
    model.load_weights(weights_path)

    with open(tokenizer_path, 'rb') as f:
        data = pickle.load(f)
    tokenizer = data['tokenizer']
    max_sequence_len = data['max_sequence_len']
    return model, tokenizer, max_sequence_len


def predict_top_five_words(model, tokenizer, seed_text, max_sequence_len):
    token_list = tokenizer.texts_to_sequences([seed_text])[0]
    token_list = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding='pre')
    predicted = model.predict(token_list, verbose=0)
    top_five_indexes = np.argsort(predicted[0])[::-1][:5]
    top_five_words = []
    inv_map = {v: k for k, v in tokenizer.word_index.items()}
    for index in top_five_indexes:
        word = inv_map.get(index, '')
        if word:
            top_five_words.append(word)
    return top_five_words


def main():
    parser = argparse.ArgumentParser(description='Train or run predictions with LSTM autocompletion')
    sub = parser.add_subparsers(dest='command')

    t = sub.add_parser('train')
    t.add_argument('--data', default='holmes.txt')
    t.add_argument('--epochs', type=int, default=50)
    t.add_argument('--out', default='.')

    p = sub.add_parser('predict')
    p.add_argument('--seed', required=True)
    p.add_argument('--model', default='lstm_model.json')
    p.add_argument('--weights', default='lstm_weights.h5')
    p.add_argument('--tokenizer', default='tokenizer.pkl')

    args = parser.parse_args()

    if args.command == 'train':
        train(data_path=args.data, epochs=args.epochs, save_dir=args.out)
    elif args.command == 'predict':
        model, tokenizer, max_sequence_len = load_model_and_tokenizer(args.model, args.weights, args.tokenizer)
        top5 = predict_top_five_words(model, tokenizer, args.seed, max_sequence_len)
        print('Top 5 predictions for "' + args.seed + '":')
        for w in top5:
            print('-', w)
    else:
        parser.print_usage()


if __name__ == '__main__':
    main()
