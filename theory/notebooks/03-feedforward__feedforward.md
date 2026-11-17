# Notebook: 03-feedforward / feedforward.ipynb

Source: `exercises/03-feedforward/feedforward.ipynb` (ARHITEKTURE NEURONSKIH MREŽA, Vježba 3: Unaprijedne neuronske mreže). 51 cells (00–50), all covered.

## Cell 00 [markdown]

<center>

## ARHITEKTURE NEURONSKIH MREŽA
## Vježba 3 <br>**Unaprijedne neuronske mreže**
*(engl. Feedforward netoworks)*

</center>

## Cell 01 [code]

```python
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
```

Output: none.

## Cell 02 [markdown]

## Prisjetimo se: **Perceptron**

> *Matematički model neurona*

## Cell 03 [markdown]

<center>
<br>
<img alt='FF' src='https://drive.google.com/uc?id=1rffcp82yWTqlQXSnAiL5wagguwV7QnyH', width = '50%'/>
</center>

[Figure: external image hosted on Google Drive (alt "FF", width 50%). The image itself is not embedded in the notebook, so its content is not available from the digest. Presumably the perceptron (mathematical model of a neuron) diagram.]

## Cell 04 [markdown]

Aktivacijska funkcija $\varphi$ koju smo koristili:

- **STEP funkcija**  <br><br>

<center>
  $\quad\quad S(z)=
\begin{cases}
    1, & \text{ako je } z\geq 0\\
    0, & \text{u protivnom}
\end{cases}$
<br><br>
<img src = 'https://upload.wikimedia.org/wikipedia/commons/a/af/Asymptote_Heaviside_function.png' width='400px'/>
</center>

[Figure: external Wikimedia image of the Heaviside step function (not embedded in the notebook); it shows the step from 0 to 1 at z = 0.]

## Cell 05 [markdown]

> **Ograničenja/nedostaci** perceptrona:
>- *ne može naučiti problem koji nije linearno razdvojiv*,
>- izlaz poprima samo dvije vrijednosti 0 i 1,
>- mala promjena ulaza može rezultirati značajnom promjenom izlaza.

## Cell 06 [markdown]

Za razliku od perceptrona, **unaprijedne neuronske mreže** mogu naučiti granice koje **nisu linearne**.

## Cell 07 [markdown]

# Unaprijedne neuronske mreže

---

## Cell 08 [markdown]

## Arhitektura unaprijedne neuronske mreže

<br>
<img alt='FF' src='https://drive.google.com/uc?id=1JgHNONCLU8FBoT-dwIykNSaybflDmdY1', width = '60%'/>

[Figure: external image hosted on Google Drive (alt "FF", width 60%), not embedded in the notebook. Presumably the architecture diagram of a feedforward network with an input layer, hidden layers and an output layer.]

## Cell 09 [markdown]

- Slojevi neuronske mreže:
  - ulazni sloj
  - skriveni slojevi
  - izlazni sloj.
- Neuroni koji pripadaju istom sloju koriste **istu** aktivacijsku funkciju $\varphi$.
- Slojevi su **potpuno povezani** (engl. *Fully-Connected*, *FC*).
- Svaki neuron sadrži numeričku vrijednost koju prosljeđuje *naprijed neuronima u višim slojevima* (**unaprijedna** neuronska mreža).

## Cell 10 [markdown]

Embedded image only (`inbox_2129486_99e562a79167150ac53daa8bc46b950f_2.png`, 1121×393 px, embedded as base64 in the cell).

[Figure: a single row of four panels with a formula header and a plot for each activation function:
- Sigmoid: g(z) = 1 / (1 + e^(-z)). S-shaped curve from about 0 to 1, passing through 1/2 at z = 0 (axis ticks at -4, 0, 4 and y ticks at 1 and 1/2).
- Tanh: g(z) = (e^z - e^(-z)) / (e^z + e^(-z)). S-shaped curve from -1 to 1, passing through 0 at z = 0 (ticks at -4, 0, 4; y ticks at 1 and -1).
- ReLU: g(z) = max(0, z). Flat at 0 for z < 0, then linear with slope 1 for z > 0 (ticks at 0 and 1; y tick at 1).
- Leaky ReLU: g(z) = max(εz, z) with ε << 1. Same shape as ReLU, but with a small negative slope for z < 0 (ticks at 0 and 1; y tick at 1).]

## Cell 11 [markdown]

## Problem klasifikacije znamenki na slikama

## Cell 12 [markdown]

Koristit ćemo **MNIST** skup podataka koji se sastoji od 70000 28x28 grayscale slika podijeljenih u 10 kategorija koje odgovaraju znamenkama 0-9.

> *"Hello World"* dubinskog strojnog učenja.

## Cell 13 [markdown]

Skenirane slike rukom pisanih znamenaka.
> U skupu za testiranje nalaze se znamenke koje su napisale osobe "čije znamenke" **nisu u skupu za treniranje**.

## Cell 14 [code]

```python
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
```

Output: none.

## Cell 15 [code]

```python
print(X_train.shape)
print(X_test.shape)
```

Output (stdout):

```
(60000, 28, 28)
(10000, 28, 28)
```

## Cell 16 [code]

```python
X_train[0]
```

Output (full array, not truncated in the digest): the first training image, a 28×28 `uint8` array (digit 5). Rows 1–5 and 26–28 are all zeros. Non-zero values start in row 6 (rows 6–25) and are concentrated in the middle columns, with a maximum of 255.

```
array([[  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   3,
         18,  18,  18, 126, 136, 175,  26, 166, 255, 247, 127,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,  30,  36,  94, 154, 170,
        253, 253, 253, 253, 253, 225, 172, 253, 242, 195,  64,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,  49, 238, 253, 253, 253, 253,
        253, 253, 253, 253, 251,  93,  82,  82,  56,  39,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,  18, 219, 253, 253, 253, 253,
        253, 198, 182, 247, 241,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,  80, 156, 107, 253, 253,
        205,  11,   0,  43, 154,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,  14,   1, 154, 253,
         90,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0, 139, 253,
        190,   2,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,  11, 190,
        253,  70,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,  35,
        241, 225, 160, 108,   1,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
         81, 240, 253, 253, 119,  25,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,  45, 186, 253, 253, 150,  27,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0,  16,  93, 252, 253, 187,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0,   0,   0, 249, 253, 249,  64,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,  46, 130, 183, 253, 253, 207,   2,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,  39,
        148, 229, 253, 253, 253, 250, 182,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,  24, 114, 221,
        253, 253, 253, 253, 201,  78,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,  23,  66, 213, 253, 253,
        253, 253, 198,  81,   2,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,  18, 171, 219, 253, 253, 253, 253,
        195,  80,   9,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,  55, 172, 226, 253, 253, 253, 253, 244, 133,
         11,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0, 136, 253, 253, 253, 212, 135, 132,  16,   0,
          0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0],
       [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0]], dtype=uint8)
```

## Cell 17 [code]

```python
# prvih 25 slika iz skupa za treniranje
fig = plt.figure(figsize=(6, 6))  # velicina slike u incima
for i in range(25):
    ax = fig.add_subplot(5, 5, i + 1, xticks=[], yticks=[])
    ax.imshow(X_train[i], cmap='gray')
```

Output: image (matplotlib figure, alt text `<Figure size 600x600 with 25 Axes>`).

[Figure: 5×5 grid of the first 25 training images, grayscale, white handwritten digits on black. Reading left to right, top to bottom: 5 0 4 1 9 / 2 1 3 1 4 / 3 5 3 6 1 / 7 2 8 6 9 / 4 0 9 1 1. The labels match `y_train[:5]` = 5, 0, 4, 1, 9 (cell 35).]

## Cell 18 [markdown]

### Priprema podataka

## Cell 19 [code]

```python
plt.figure(figsize = (3,3))
im = plt.imshow(X_train[0], cmap='gray')
plt.xticks([]), plt.yticks([])
plt.colorbar(im, fraction=0.045)
plt.grid(False)
plt.show()
```

Output: image (alt text `<Figure size 300x300 with 2 Axes>`).

[Figure: a 28×28 grayscale image of the handwritten digit 5 on a black background, with a vertical colorbar on the right running from 0 (black) to 250 (white) with ticks at 0, 50, 100, 150, 200, 250. No axis ticks.]

## Cell 20 [code]

```python
print(X_train.dtype)
print(f'min: {np.min(X_train)}, max: {np.max(X_train)}')
```

Output (stdout):

```
uint8
min: 0, max: 255
```

## Cell 21 [markdown]

Podaci iz skupa za treniranje pohranjeni su u array oblika $(60000, 28, 28)$ tipa `uint8` s vrijednostima u $[0,255]$.
- Podatke transformiramo u `flaot32` array istog oblika s vrijednostima u $[0,1]$.

## Cell 22 [code]

```python
X_train = X_train.astype('float32') / 255.0
```

Output: none.

## Cell 23 [markdown]

Analgno napravimo i sa skupom za testiranje

## Cell 24 [code]

```python
X_test = X_test.astype('float32') / 255.0
```

Output: none.

## Cell 25 [markdown]

### Implementirajmo neuronsku mrežu za klasifikaciju znamenki

## Cell 26 [code]

```python
model = tf.keras.Sequential([
    tf.keras.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])
```

Output: none.

## Cell 27 [markdown]

#### Softmax aktivacijska funkcija
modelira distribuciju vjerojatnosti po klasama.
> *izlazni sloj kod višeklasne klasifikacije*

<br>
<img alt='softmax.png' src='https://drive.google.com/uc?id=1uqz-qfeDDE25RU-ckzumDCSc7-wYhFg8' width='50%'>

[Figure: external image hosted on Google Drive (alt "softmax.png", width 50%), not embedded in the notebook.]

## Cell 28 [code]

```python
model.summary()
```

Output (Keras model summary, rendered table, no truncation):

```
Model: "sequential_1"

┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ flatten_1 (Flatten)             │ (None, 784)            │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_3 (Dense)                 │ (None, 64)             │        50,240 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_4 (Dense)                 │ (None, 64)             │         4,160 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_5 (Dense)                 │ (None, 10)             │           650 │
└─────────────────────────────────┴────────────────────────┴───────────────┘

 Total params: 55,050 (215.04 KB)
 Trainable params: 55,050 (215.04 KB)
 Non-trainable params: 0 (0.00 B)
```

## Cell 29 [code]

```python
64*784+64
```

Output: `50240`

## Cell 30 [code]

```python
y_train
```

Output (numpy repr, elided in the middle by numpy itself, not by the digest):

```
array([5, 0, 4, ..., 5, 6, 8], dtype=uint8)
```

## Cell 31 [code]

```python
# kompajliramo model
model.compile(
    loss='categorical_crossentropy',
    optimizer='sgd',
    metrics=['accuracy']
  )
```

Output: none.

## Cell 32 [markdown]

- `loss`: funkcija koja se minimizira za vrijeme treniranja
- `optimizer`: algoritam koji određuje na koji način će se težine mreže za vrijeme treniranja ažurirati s ciljem smanjenja `loss`-a na podacima iz skupa za treniranje
- `metrics`: metrika koja se (uz `loss`) prati za vrijeme treniranja

## Cell 33 [markdown]

**Categorical-crossentropy** loss
- "mjeri razliku dviju distribucija" (koristimo je za problem **višeklasne klasifikacije**)
$$L(\boldsymbol{\hat{y}, \boldsymbol{y}}) = - \sum\limits_{i=0}^{9}y_i\log\hat{y}_i$$
- zahtijeva **one-hot** kodiranje labela.
><img src ='https://drive.google.com/uc?id=1ty7gt7EI2bgkvW5bcoIbxJNjc7zFIikd' alt='onehot' width='70%'>

[Figure: external image hosted on Google Drive (alt "onehot", width 70%), not embedded in the notebook. Presumably an illustration of one-hot label encoding.]

## Cell 34 [markdown]

Koristimo [`tf.keras.utils.to_categorical`](https://www.tensorflow.org/api_docs/python/tf/keras/utils/to_categorical)

## Cell 35 [code]

```python
y_train[:5]
```

Output: `array([5, 0, 4, 1, 9], dtype=uint8)`

## Cell 36 [code]

```python
tf.keras.utils.to_categorical(y_train)[:5]
```

Output (first 5 rows of the one-hot matrix, shape 5×10, not truncated):

```
array([[0., 0., 0., 0., 0., 1., 0., 0., 0., 0.],
       [1., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
       [0., 0., 0., 0., 1., 0., 0., 0., 0., 0.],
       [0., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
       [0., 0., 0., 0., 0., 0., 0., 0., 0., 1.]])
```

## Cell 37 [markdown]

#### Treniranje modela

## Cell 38 [markdown]

Metoda `fit` koju pozivamo za treniranje mreže kao rezultat vraća `History` objekt.

- u atributu `history` `History` objekta (`History.history`) su spremljeni zapisi/logovi vrijednosti *loss*-a i ostalih metrika koje se prate po epohama.

## Cell 39 [code]

```python
povijest = model.fit(X_train, tf.keras.utils.to_categorical(y_train), epochs=10, batch_size=32)
```

Output (stdout, progress bars stripped; per-epoch values, 1875 steps per epoch = 60000 / 32):

```
Epoch 1/10   accuracy: 0.8082 - loss: 0.7210   (6s, 3ms/step)
Epoch 2/10   accuracy: 0.9071 - loss: 0.3242   (5s, 2ms/step)
Epoch 3/10   accuracy: 0.9224 - loss: 0.2675   (4s, 2ms/step)
Epoch 4/10   accuracy: 0.9324 - loss: 0.2327   (6s, 3ms/step)
Epoch 5/10   accuracy: 0.9397 - loss: 0.2074   (4s, 2ms/step)
Epoch 6/10   accuracy: 0.9458 - loss: 0.1870   (4s, 2ms/step)
Epoch 7/10   accuracy: 0.9499 - loss: 0.1712   (5s, 3ms/step)
Epoch 8/10   accuracy: 0.9542 - loss: 0.1570   (4s, 2ms/step)
Epoch 9/10   accuracy: 0.9577 - loss: 0.1455   (4s, 2ms/step)
Epoch 10/10  accuracy: 0.9613 - loss: 0.1352   (6s, 3ms/step)
```

Output is complete (not truncated).

## Cell 40 [markdown]

#### SGD (*stohastic gradient descent*)

> **Ideja:** ažuriraj težine u smjeru negativnog gradijenta

$$\boldsymbol{w}^{(k+1)} \leftarrow \boldsymbol{w}^{(k)} - \alpha \cdot \nabla_\boldsymbol{w} J(\boldsymbol{w}^{(k)}; \text{podaci})$$

- $J$ - funkcija cijene (prosječan `loss` na podacima)
- $\alpha$ - stopa učenja

<br>

<center>
<img src = 'https://images.deepai.org/glossary-terms/dd6cdd6fcfea4af1a1075aac0b5aa110/sgd.png' width=50%>
</center>

[Figure: external image hosted on deepai.org (not embedded in the notebook), an SGD illustration.]

## Cell 41 [code]

```python
fig = plt.figure(figsize = (15,4))

plt.subplot(1, 2, 1)
plt.title("Loss")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.plot(range(1,11), povijest.history["loss"], label="training")
plt.legend()

plt.subplot(1, 2, 2)
plt.title("model accuracy")
plt.xlabel("epoch")
plt.ylabel("accuracy")
plt.plot(range(1,11), povijest.history["accuracy"], label="training")
plt.legend()

plt.show()
```

Output: image (alt text `<Figure size 1500x400 with 2 Axes>`).

[Figure: two line plots, both with one series labelled "training" and x-axis "epoch" from 1 to 10.
- Left, "Loss": y-axis "loss". Falls steeply from about 0.72 at epoch 1 to about 0.32 at epoch 2, then flattens gradually: about 0.27 (epoch 3), 0.23 (4), 0.21 (5), 0.19 (6), 0.17 (7), 0.16 (8), 0.15 (9), about 0.135 at epoch 10.
- Right, "model accuracy": y-axis "accuracy", ticks 0.82 to 0.96. Rises from about 0.81 at epoch 1 to about 0.91 at epoch 2, then slowly up to about 0.961 at epoch 10. Still rising at the end, so the model was not yet converged after 10 epochs.]

## Cell 42 [markdown]

### Evaluacija modela

## Cell 43 [code]

```python
test_loss, test_acc = model.evaluate(X_test, tf.keras.utils.to_categorical(y_test))
print('Test loss: {:.4f}\nTest accuracy: {:.2f}%'.format(test_loss, test_acc*100))
```

Output (stdout):

```
313/313 ━━━━━━━━━━━━━━━━━━━━ 1s 2ms/step - accuracy: 0.9609 - loss: 0.1345
Test loss: 0.1345
Test accuracy: 96.09%
```

## Cell 44 [code]

```python
model.predict(np.expand_dims(X_test[0], 0))
```

Output (stdout and return value, a 1×10 softmax vector, not truncated):

```
1/1 ━━━━━━━━━━━━━━━━━━━━ 0s 70ms/step

array([[4.8168786e-05, 1.2453924e-07, 6.1415695e-04, 3.4471101e-03,
        1.1125526e-08, 9.5232635e-06, 7.8634828e-11, 9.9579585e-01,
        1.4900122e-05, 7.0124341e-05]], dtype=float32)
```

The largest probability is at index 7 (0.99579585).

## Cell 45 [code]

```python
y_test[0]
```

Output: `np.uint8(7)`

## Cell 46 [markdown]

#### Matrica konfuzije

## Cell 47 [code]

```python
import seaborn as sns
from sklearn.metrics import confusion_matrix
```

Output: none.

## Cell 48 [code]

```python
y_test_pred = model.predict(X_test)
print(y_test_pred[:3])
```

Output (stdout, first 3 of the 10000 softmax rows, not truncated):

```
313/313 ━━━━━━━━━━━━━━━━━━━━ 1s 1ms/step
[[4.81686475e-05 1.24539000e-07 6.14155200e-04 3.44710681e-03
  1.11254845e-08 9.52324535e-06 7.86345364e-11 9.95795846e-01
  1.49000798e-05 7.01242097e-05]
 [9.42365659e-05 2.14532876e-04 9.96704400e-01 2.28188350e-03
  1.29321265e-09 4.31875415e-05 2.37881482e-04 3.06813752e-09
  4.23912716e-04 1.78113246e-09]
 [5.19991809e-05 9.83362913e-01 6.77205157e-03 7.91123894e-04
  1.40780714e-04 9.82597936e-04 8.33659607e-04 2.97665922e-03
  3.74350743e-03 3.44707747e-04]]
```

## Cell 49 [code]

```python
y_test_pred = [np.argmax(x) for x in y_test_pred]
print(y_test_pred[:3])
```

Output (stdout): `[np.int64(7), np.int64(2), np.int64(1)]`

## Cell 50 [code]

```python
mat = confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(5, 5))
sns.set(font_scale=1) # malo veći font
sns.heatmap(mat.T, square=True, annot=True, fmt='d', cbar=False)
plt.xlabel('Točna znamenka')
plt.ylabel('Predviđena znamenka')
plt.show()
```

Output: image (alt text `<Figure size 500x500 with 1 Axes>`).

[Figure: 10×10 annotated heatmap (no colorbar), dark background with light cells for high counts. Matrix is transposed, so rows (y-axis, "Predviđena znamenka", predicted digit) and columns (x-axis, "Točna znamenka", true digit) run 0–9. Diagonal cells (correct predictions), read as true digit: 0: 968, 1: 1116, 2: 989, 3: 974, 4: 945, 5: 842, 6: 927, 7: 975, 8: 925, 9: 948. Sum of the diagonal is 9609, i.e. 96.09% of 10000, matching the test accuracy in cell 43. Largest off-diagonal counts (true → predicted): 4→9: 22; 9→4: 19; 7→9: 17; 7→2: 16; 6→0: 13; 5→8: 12; 3→8: 11; 9→3: 11; 5→6: 11; 2→0: 10; 5→0: 10; 8→3: 10. Most other off-diagonal values are below 10.]

## Key takeaways

**Concepts**
- Perceptron (step activation) is limited: only linearly separable problems, binary output, and small input changes can cause large output changes. Feedforward (FC) networks with hidden layers and non-linear activations can learn non-linear decision boundaries.
- Feedforward network: input layer, hidden layers, output layer; neurons in one layer share the same activation; fully connected layers; information flows forward only.
- Activation functions shown in cell 10 (embedded image): sigmoid, tanh, ReLU, leaky ReLU. Used in the model: ReLU in the hidden layers, softmax at the output.
- Softmax: models a probability distribution over classes, used in the output layer of multi-class classification.
- Categorical cross-entropy: L = -Σ y_i log(ŷ_i) over 10 classes; requires one-hot labels (`tf.keras.utils.to_categorical`).
- SGD update rule: w(k+1) = w(k) − α·∇J(w(k)); J is the average loss on the data, α the learning rate.
- Data preparation: MNIST (60000 train, 10000 test, 28×28 grayscale, uint8 in 0–255), scaled to float32 in [0, 1]. Test set contains writers not present in the training set.

**Model and hyperparameters**
- Architecture: Input(28, 28) → Flatten (784) → Dense 64 ReLU → Dense 64 ReLU → Dense 10 softmax.
- Parameters: 55,050 total (all trainable). Dense(64) on 784 inputs: 784×64 + 64 = 50,240 (verified in cell 29). Dense(64) on 64: 4,160. Dense(10) on 64: 650.
- Compile: loss `categorical_crossentropy`, optimizer `'sgd'` (Keras default learning rate, not set explicitly in the notebook), metric `accuracy`.
- Training: `epochs=10`, `batch_size=32` (1875 steps per epoch). No validation split is used.

**Results**
- Training, final epoch 10: accuracy 0.9613, loss 0.1352. Loss falls steeply in epoch 1–2 and then slowly; accuracy is still rising at epoch 10.
- Test: loss 0.1345, accuracy 96.09%.
- Single-sample check (cell 44): test sample 0 (label 7) gets softmax probability 0.9958 for class 7; `argmax` gives 7 (cell 45 confirms the label is 7).
- First 3 test predictions: 7, 2, 1 (cell 49), matching the true labels 7, 2, 1.
- Confusion matrix (cell 50) shows strong diagonal values. The most frequent confusions are 4↔9 (true 4 predicted as 9: 22; true 9 predicted as 4: 19) and true 7 predicted as 9 (17) or as 2 (16).

**Author's answers versus task**
- The notebook has no explicit numbered tasks or questions in the digest. Most markdown cells are lecture text in Croatian, which is transcribed above as is. The code cells implement the steps: load data, check shapes and dtype, plot samples, normalize, build the model, compile, fit, plot the learning curves, evaluate, predict, and build the confusion matrix.
- Cells that look like the author's own checks: cell 29 (`64*784+64`, verifies the first Dense layer parameter count), cell 35 and 36 (comparing labels with their one-hot encoding), cell 44 and 45 (single-sample prediction against the label), and cell 49 (argmax to class labels).
- The confusion-matrix heatmap is drawn on the transposed matrix (`mat.T`), so rows are predicted digits and columns are true digits. The axis labels are set to match this.
- Typos in the source markdown (e.g. "netoworks", "flaot32", "Analgno") are preserved in the transcription.
