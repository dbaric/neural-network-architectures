# Vježba 3: Zadatak za samostalan rad (03-feedforward, DrazenBaric_Vj03)

Source: `exercises/03-feedforward/DrazenBaric_Vj03.ipynb` (14 cells, 0 to 13)

## Cell 00 [markdown]

```markdown
# Vježba 3: *Zadatak za samostalan rad*


> Drazen Baric
```

## Cell 01 [code]

```python
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
```

Output (error, traceback abbreviated in the middle frames):

```
A module that was compiled using NumPy 1.x cannot be run in
NumPy 2.2.6 as it may crash. To support both 1.x and 2.x
versions of NumPy, modules must be compiled with NumPy 2.0.
Some module may need to rebuild instead e.g. with 'pybind11>=2.12'.

If you are a user of the module, the easiest solution will be to
downgrade to 'numpy<2' or try to upgrade the affected module.
We expect that some modules will need time to support NumPy 2.

Traceback (most recent call last):
  ... (35 frames in total; the IPython/ipykernel, tensorflow and keras frames are omitted here) ...
  File ".../keras/src/visualization/draw_bounding_boxes.py", line 11, in <module>
    import cv2
  File ".../cv2/__init__.py", line 181, in <module>
    bootstrap()
  File ".../cv2/__init__.py", line 153, in bootstrap
    native_module = importlib.import_module("cv2")

--- ERROR --- AttributeError: _ARRAY_API not found
```

Note: the import of `tensorflow` failed in this cell because of a NumPy 1.x vs 2.x binary incompatibility (`cv2` was compiled against NumPy 1.x, the environment has NumPy 2.2.6). The digest does not show a re-run of this cell; later cells produced output.

## Cell 02 [markdown]

```markdown
## Zadatci
<br>

1. Istrenirajte unaprijednu neuronsku mrežu s tri *skrivena* sloja za klasifikaciju slika iz **MNIST** skupa podataka koristeći koristeći `sparse_categorical_crossentropy` funkciju gubitka umjesto `categorical_crossentropy` funkcije gubitka.
> *Mreža na izlazu daje distribuciju vjerojatnosti po klasama.*

<br>

2. Prikažite **slučajan** uzorak od 18 **pogrešno klasificiranih** primjera iz skupa za testiranje zajedno s **distribucijom** (predviđenih) **vjerojatnosti** po klasama.

> Napraviti vizualizaciju po uzoru na onu iz *Vježbe 1*:
>
> <img alt="vizualizacija" src="https://drive.google.com/uc?id=1wfW_P1rdCdxn5KuWF953KIoy-uSjxFms" width=700px>



<br>

3. Usporedite prosječnu "sigurnost" modela u predviđanja pogrešno klasificiranih primjera i prosječnu "sigurnost" u predviđanja dobro klasificiranih primjera **iz skupa za testiranje**.

  - "*Sigurnost*": *vjerojatnost koju je neuronska mreža pridjelila klasi koju predviđa*
```

## Cell 03 [markdown]

```markdown
#### Rješenje 1.
> treniranje i evaluacija modela
```

## Cell 04 [code]

```python
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
```

No output.

## Cell 05 [code]

```python
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0
```

No output.

## Cell 06 [code]

```python
model = tf.keras.Sequential([
    tf.keras.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])
```

No output.

## Cell 07 [code]

```python
model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='sgd',
    metrics=['accuracy']
)
```

No output.

## Cell 08 [code]

```python
povijest = model.fit(X_train, y_train, epochs=10, batch_size=32)
```

Output: Keras training log, 10 epochs, 1875 steps per epoch (60000 / 32). The progress-bar lines are not all reproduced; the epoch-end summary line of each epoch is:

| Epoch | accuracy | loss |
|------:|---------:|-----:|
| 1  | 0.7748 | 0.7553 |
| 2  | 0.9145 | 0.2937 |
| 3  | 0.9330 | 0.2308 |
| 4  | 0.9447 | 0.1922 |
| 5  | 0.9516 | 0.1658 |
| 6  | 0.9571 | 0.1456 |
| 7  | 0.9617 | 0.1302 |
| 8  | 0.9650 | 0.1181 |
| 9  | 0.9685 | 0.1073 |
| 10 | 0.9710 | 0.0986 |

The per-step time was about 333 to 356 microseconds once training was under way (the first batches of epoch 1 were slower, up to 382 microseconds). The log was not truncated in the digest.

## Cell 09 [code]

```python
test_loss, test_acc = model.evaluate(X_test, y_test)
print('Test loss: {:.4f}\nTest accuracy: {:.2f}%'.format(test_loss, test_acc*100))
```

Output:

```
Test loss: 0.1118
Test accuracy: 96.54%
```

The evaluate progress bar (313 batches) is not reproduced.

## Cell 10 [markdown]

```markdown
#### Rješenje 2
> vizualizacija uzorka pogrešno razvrstanih primjera
```

## Cell 11 [code]

```python
probs = model.predict(X_test)
pred = probs.argmax(axis=1)
wrong = np.where(pred != y_test)[0]
sample = np.random.choice(wrong, 18, replace=False)

fig = plt.figure(figsize=(12, 12))
for k, i in enumerate(sample):
    ax = fig.add_subplot(6, 6, 2*k + 1, xticks=[], yticks=[])
    ax.imshow(X_test[i], cmap='gray')
    ax.set_title(f'{y_test[i]} -> {pred[i]}')
    ax = fig.add_subplot(6, 6, 2*k + 2)
    ax.bar(range(10), probs[i])
    ax.set_xticks(range(10))
    ax.set_ylim(0, 1)
plt.tight_layout()
plt.show()
```

Output: `model.predict` progress bar (313 batches), no printed text.

[Figure: 6 rows by 6 columns of subplots, shown as 18 pairs. Each pair is an MNIST test image (grayscale, title "true -> predicted", no axis ticks) followed by a bar chart of the 10-class predicted probability distribution (x-axis: classes 0 to 9, y-axis: probability from 0 to 1). Samples are randomly drawn, so the set changes per run. Values below are read approximately from the bars. Reading order is row by row, left to right, one pair per sample:
1. 2 -> 8: class 2 about 0.40, class 8 about 0.40, class 3 about 0.10, class 0 about 0.08 (2 and 8 nearly tied, wrong one slightly ahead).
2. 8 -> 7: class 7 about 0.44, class 8 about 0.30, class 3 about 0.16.
3. 4 -> 9: class 9 about 0.60, class 4 about 0.40.
4. 5 -> 8: class 8 about 0.70, class 5 about 0.29.
5. 5 -> 3: class 3 about 0.57, class 5 about 0.37.
6. 5 -> 3: class 3 about 0.52, class 5 about 0.38, class 9 about 0.08.
7. 4 -> 9: class 9 about 0.60, class 4 about 0.39.
8. 4 -> 9: class 9 about 0.82, class 4 about 0.17.
9. 7 -> 9: class 9 about 0.58, class 7 about 0.41.
10. 4 -> 9: class 9 about 0.93, class 4 about 0.06.
11. 5 -> 3: class 3 about 0.59, class 5 about 0.35.
12. 7 -> 2: class 2 about 0.54, class 1 about 0.26, class 7 about 0.17.
13. 3 -> 1: class 1 about 0.66, class 3 about 0.31.
14. 8 -> 0: class 0 about 0.42, class 2 about 0.33, class 8 about 0.21.
15. 3 -> 7: class 7 about 0.68, class 2 about 0.29.
16. 9 -> 3: class 3 about 0.97, all others near 0.
17. 7 -> 9: class 9 about 0.42, class 7 about 0.35, class 3 about 0.21.
18. 7 -> 2: class 2 about 0.86, class 3 about 0.12.
Note: the figure has 18 pairs in total, and the title text is the true label followed by the predicted label. The bar charts show that in most cases the predicted class has the highest bar, and that several errors are split between two or three classes.]

## Cell 12 [markdown]

```markdown
#### Rješenje 3
> "sigurnost" u dobro klasificirane primjere vs. "sigurnost" u pogrešno klasificirane primjere
>>
```

## Cell 13 [code]

```python
conf = probs.max(axis=1)
print(f'pogrešno klasificirani: {conf[pred != y_test].mean():.4f}')
print(f'dobro klasificirani: {conf[pred == y_test].mean():.4f}')
```

Output:

```
pogrešno klasificirani: 0.7096
dobro klasificirani: 0.9745
```

## Key takeaways

- Task 1 (author's work, labelled "Rješenje 1"): a feedforward network for MNIST with `Flatten` on 28x28 inputs, three hidden `Dense(64, relu)` layers, and a `Dense(10, softmax)` output. Pixel values are scaled to [0, 1] (`/ 255.0`). Loss is `sparse_categorical_crossentropy`, which takes integer labels, so one-hot encoding is not needed. This was the task's requirement.
- Hyperparameters: optimizer `sgd` (Keras default learning rate, not set explicitly), batch size 32, 10 epochs, 1875 steps per epoch. No validation split and no callbacks were used.
- Results: training accuracy rose from 0.7748 (epoch 1) to 0.9710 (epoch 10), training loss fell from 0.7553 to 0.0986. Test set: loss 0.1118, accuracy 96.54%.
- Task 2 (author's work, "Rješenje 2"): random sample of 18 misclassified test images, each shown with its predicted class distribution. The title format is true -> predicted. The visualization follows the layout of the Exercise 1 reference figure described in the task.
- Task 3 (author's work, "Rješenje 3"): mean confidence (the max predicted probability, the "sigurnost" from the task) was 0.7096 for misclassified test samples and 0.9745 for correctly classified ones. The comparison answers the task: the model is much less certain on its errors, though it is still fairly confident on average (about 0.71). The notebook gives no written conclusion, only the two numbers.
- The task statements are written in Croatian. The answers are code and printed numbers only, with no prose answers or written commentary from the student.
- Concepts: feedforward (fully connected) network, softmax output as a probability distribution over classes, cross-entropy loss, mini-batch SGD, confidence as the max softmax probability, and error analysis through misclassified samples.
- Environment issue: cell 01 failed with a NumPy 1.x/2.x incompatibility in `cv2` (`AttributeError: _ARRAY_API not found`). The digest does not show how it was resolved; cells 04 to 07 ran with no printed output, and output appears from cell 08 onward.
