# Module 01 — Python for ML

> You already know Python. This module is about the patterns ML code uses constantly — things that feel weird at first but become muscle memory fast.

---

## 1. List Comprehensions & Generator Expressions

In ML you're constantly transforming sequences of data. Comprehensions are the idiomatic way.

```python
# Regular loop
squares = []
for x in range(10):
    squares.append(x ** 2)

# List comprehension — same thing, one line
squares = [x ** 2 for x in range(10)]

# With filter
even_squares = [x ** 2 for x in range(10) if x % 2 == 0]

# Generator — doesn't load everything into memory (important for large datasets)
squares_gen = (x ** 2 for x in range(10))
```

**Why it matters in ML:** Feature transformations, filtering samples, normalizing values — you'll write these constantly.

---

## 2. Lambda Functions

Short anonymous functions. Used heavily in sorting, mapping, and pandas `.apply()`.

```python
double = lambda x: x * 2

# Common in ML: sorting by a computed value
data = [("alice", 0.9), ("bob", 0.6), ("carol", 0.75)]
sorted_data = sorted(data, key=lambda x: x[1], reverse=True)
```

---

## 3. Map, Filter, Zip

```python
values = [1, 2, 3, 4, 5]

# map — apply a function to every element
doubled = list(map(lambda x: x * 2, values))

# filter — keep elements that pass a test
evens = list(filter(lambda x: x % 2 == 0, values))

# zip — pair up two lists (huge in ML for pairing features with labels)
features = [0.1, 0.5, 0.9]
labels   = [0,   1,   1  ]
paired   = list(zip(features, labels))
# → [(0.1, 0), (0.5, 1), (0.9, 1)]
```

---

## 4. Decorators

Wrap a function to add behaviour without changing its code. Used for timing, logging, and caching — all common in ML experiments.

```python
import time

def timer(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        print(f"{func.__name__} took {time.time() - start:.4f}s")
        return result
    return wrapper

@timer
def train_model(data):
    time.sleep(1)  # simulating training
    return "model"
```

---

## 5. Dataclasses

Clean way to define config objects — replacing messy dicts or long `__init__` methods.

```python
from dataclasses import dataclass

@dataclass
class ModelConfig:
    learning_rate: float = 0.001
    epochs: int = 10
    batch_size: int = 32
    dropout: float = 0.2

cfg = ModelConfig(learning_rate=0.01, epochs=50)
print(cfg.learning_rate)  # 0.01
```

**Why it matters:** Every ML project needs a config. Dataclasses give you type hints, defaults, and a nice repr for free.

---

## 6. OOP for ML

ML code is full of classes — models, datasets, pipelines, trainers.

```python
class Dataset:
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

    def split(self, ratio=0.8):
        split_idx = int(len(self) * ratio)
        train = Dataset(self.features[:split_idx], self.labels[:split_idx])
        val   = Dataset(self.features[split_idx:], self.labels[split_idx:])
        return train, val
```

**Why it matters:** PyTorch's `Dataset` class works exactly like this. Understanding dunder methods (`__len__`, `__getitem__`) is essential.

---

## 7. File I/O — CSV and JSON

```python
import csv, json

# Read CSV
with open("data.csv") as f:
    reader = csv.DictReader(f)
    rows = [row for row in reader]

# Write JSON
config = {"lr": 0.001, "epochs": 10}
with open("config.json", "w") as f:
    json.dump(config, f, indent=2)

# Read JSON
with open("config.json") as f:
    config = json.load(f)
```

---

## 8. Type Hints

Make your ML code readable and catch bugs early.

```python
from typing import List, Tuple, Optional

def normalize(values: List[float]) -> List[float]:
    min_val, max_val = min(values), max(values)
    return [(v - min_val) / (max_val - min_val) for v in values]

def train(
    features: List[List[float]],
    labels: List[int],
    epochs: int = 10,
    lr: float = 0.001
) -> Optional[dict]:
    ...
```

---

## 9. *args and **kwargs

You'll see these everywhere in ML libraries — PyTorch, sklearn, Hugging Face all use them.

```python
def log_metrics(*args, **kwargs):
    for metric in args:
        print(metric)
    for key, value in kwargs.items():
        print(f"{key}: {value}")

log_metrics("accuracy", "loss", epoch=1, lr=0.001)
```

---

## Key Takeaways

- Comprehensions > loops for data transformations
- `zip` is your best friend for pairing features and labels
- Dataclasses for configs — always
- Learn dunder methods — PyTorch Dataset relies on them
- Type hint everything — ML code gets complex fast
