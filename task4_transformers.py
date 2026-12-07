
from transformers import AutoTokenizer, pipeline


# 1. DistilBERT Tokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

sentences = [
    "I love learning artificial intelligence",
    "Machine learning is very interesting"
]

print("TOKENIZER OUTPUT")

for sentence in sentences:

    tokens = tokenizer.tokenize(sentence)

    encoded = tokenizer(
        sentence,
        padding=True,
        truncation=True
    )

    print("\nSentence:", sentence)
    print("Tokens:", tokens)
    print("Input IDs:", encoded["input_ids"])
    print("Attention Mask:", encoded["attention_mask"])


# 2. Sentiment Analysis Pipeline

print("\nSENTIMENT ANALYSIS")

sentiment_model = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

sentiment_sentences = [
    "I really enjoyed this movie",
    "The food was terrible",
    "The service was excellent"
]

sentiment_results = sentiment_model(sentiment_sentences)

for sentence, result in zip(sentiment_sentences, sentiment_results):

    print(sentence)
    print(result)


# 3. Named Entity Recognition Pipeline

print("\nNAMED ENTITY RECOGNITION")

ner_model = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)

ner_sentences = [
    "Elon Musk works at Tesla",
    "Google is located in California",
    "Virat Kohli plays cricket for India"
]

for sentence in ner_sentences:

    results = ner_model(sentence)

    print("\nSentence:", sentence)
    print("Entities:", results)
