# Vježba 4: Implementacija unaprijedne neuronske mreže "from scratch"

Source: `exercises/04-nn-from-scratch/nn_from_scratch.ipynb` (66 cells, indices 0 to 65; no image outputs)

## Cell 0 [markdown]

<center>

## ARHITEKTURE NEURONSKIH MREŽA
## Vježba 4 <br>**Implementacija unaprijedne neuronske mreže** "***from scratch***"

<br>

Originalni kod:
[Michael Nielsen - Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/)

</center>

## Cell 1 [code]

```python
import numpy as np
import random
from time import time
```

Output: none.

## Cell 2 [markdown]

`jdc` - Jupyter Dynamic Classes

## Cell 3 [code]

```python
!pip install jdc            # instaliramo paket u colabu
```

Output (stream):

```
Collecting jdc
  Downloading jdc-0.0.9-py2.py3-none-any.whl.metadata (817 bytes)
Downloading jdc-0.0.9-py2.py3-none-any.whl (2.1 kB)
Installing collected packages: jdc
Successfully installed jdc-0.0.9
```

## Cell 4 [code]

```python
import jdc
```

Output: none.

## Cell 5 [markdown]

# Neuronska mreža

## Cell 6 [markdown]

### Aktivacijska funkcija: **sigmoidna** funkcija

Sigmoidna funkcija $\sigma: \mathbb{R} \to \mathbb{R}$ definirana  je s

$$\sigma(z) = \frac{1}{1+e^{-z}}, \quad \forall z\in\mathbb{R}.$$

## Cell 7 [markdown]

<img alt = 'sigmoidna_funkcija' src = 'https://miro.medium.com/max/4384/1*6A3A_rt4YmumHusvTvVTxw.png'  width = '70%' />

[Figure: markdown image (external URL, not a cell output). Alt text "sigmoidna_funkcija". Image content not inspected.]

## Cell 8 [code]

```python
def sigmoid(z):
  """
  ulaz: array z
  izlaz: array istog oblika kao i z sa vrijednostima dobivenim primjenom sigmoidne funkcije po elementima
  """
  return 1.0 / (1.0 + np.exp(-z))
```

Output: none.

## Cell 9 [code]

```python
sigmoid(np.array([1.25, 10, -5]))
```

Output:

```
array([0.77729986, 0.9999546 , 0.00669285])
```

## Cell 10 [markdown]

##### Derivacija sigmoidne funkcije:

## Cell 11 [code]

```python
def sigmoid_derivacija(z):
  return sigmoid(z) * (1 - sigmoid(z))
```

Output: none.

## Cell 12 [markdown]

Izvod:

> $ \begin{align}
\sigma'(z) &= \left( \frac{1}{1+e^{-z}} \right)' \\
           &= -\frac{1}{(1+e^{-z})^2}\cdot (1+e^{-z})' \\
           &= -\frac{1}{(1+e^{-z})^2} \cdot e^{-z} \cdot (-1) \\
           &= \frac{e^{-z}}{(1+e^{-z})^2} \\
           &= \frac{1}{1+e^{-z}} \cdot \frac{e^{-z}}{1+e^{-z}} \\
           &= \sigma(z) \cdot \frac{e^{-z} + 1 - 1}{1+e^{-z}} \\
           &= \sigma(z) \left(1 - \sigma(z)\right)
\end{align}$

## Cell 13 [markdown]

### Funkcija gubitka:

> $L(\boldsymbol{y},\boldsymbol{\hat{y}})= - \sum\limits_{i}\big(y_i\log\hat{y_i} + (1-y_i)\log(1-\hat{y_i})\big)$

## Cell 14 [code]

```python
class CrossEntropyCost:
    @staticmethod
    def fn(a, y):
        """Return the cost associated with an output ``a`` and desired output
        ``y``.  Note that np.nan_to_num is used to ensure numerical
        stability.  In particular, if both ``a`` and ``y`` have a 1.0
        in the same slot, then the expression (1-y)*np.log(1-a)
        returns nan.  The np.nan_to_num ensures that that is converted
        to the correct value (0.0).
        """
        return np.sum(np.nan_to_num(-y*np.log(a)-(1-y)*np.log(1-a)))

    @staticmethod
    def delta(z, a, y):
        """Return the error delta from the output layer.  Note that the
        parameter ``z`` is not used by the method.  It is included in
        the method's parameters in order to make the interface
        consistent with the delta method for other cost classes.
        """
        return (a-y)
```

Output: none.

## Cell 15 [markdown]

`np.nan_to_num`: za numeričku stabilnost
  - zamijeni `nan` vrijednosti s 0, `infinity` s najvećim floating point brojem

## Cell 16 [markdown]

##### Primjer

---

## Cell 17 [code]

```python
CrossEntropyCost.fn(a = np.array([0.25, 0.25, 0.9]),
                    y = np.array([0, 0, 1]))
```

Output:

```
np.float64(0.6807246605613881)
```

## Cell 18 [code]

```python
CrossEntropyCost.fn(a = np.array([0.25, 0.25, 0.5]),
                    y = np.array([0, 0, 1]))
```

Output:

```
np.float64(1.268511325463507)
```

## Cell 19 [markdown]

## Implementacija neuronske mreže

## Cell 20 [markdown]

Konstruktor klase `Network`

## Cell 21 [code]

```python
class Network:

  def __init__(self, sizes, cost=CrossEntropyCost):
    """
    sizes - lista koja sadrži broj neurona po slojevima
            npr. [4,3,2] predstavlja mrezu koja ima tri sloja koji redom imaju 4 (ulazi), 3 i 2 neurona.
    """
    self.num_layers = len(sizes)                              # broj slojeva
    self.sizes = sizes                                        # broj neurona po sloju
    self.default_weight_initializer()                         # inicijalizacija težina
    self.cost = cost                                          # funkcija cijene koja se koristi
```

Output: none.

## Cell 22 [markdown]

#### Zadana inicijalizacija težina mreže
  - za **inicijalizaciju pomaka** (***biasa***) se koristi jedinična normalna distribucija $X\sim \mathcal{N}(0,1)$
      - *biasi* (težine bridova koje povezuju odgovarajući neuron s neuronom konstantne vrijednosti 1)
  - za **inicijalizaciju težina** se koristi normalna distribucija $X\sim \mathcal{N}(0,\frac{2}{n_{in}})$ gdje je $n_{in}$ broj bridova koji povezuje dani neuron s neuronima prethodnog sloja (***He-Normalna*** inicijalizacija).

## Cell 23 [code]

```python
%%add_to Network
def default_weight_initializer(self):
    self.biases = [np.random.randn(y, 1) for y in self.sizes[1:]]
    self.weights = [np.random.randn(y, x)*(np.sqrt(2/x))
                   for x, y in zip(self.sizes[:-1], self.sizes[1:])]
```

Output: none.

## Cell 24 [markdown]

##### Primjer

---

## Cell 25 [code]

```python
nn = Network([4,3,2])
```

Output: none.

## Cell 26 [code]

```python
biasi = nn.biases
print('b1')
print(biasi[0])
print('\nb2')
print(biasi[1])
```

Output (stream):

```
b1
[[0.40094103]
 [1.21728187]
 [0.73670145]]

b2
[[-0.2131987 ]
 [-0.49212969]]

```

## Cell 27 [code]

```python
tezine = nn.weights
for i in range(len(tezine)):
  print(f'Tezine {i+1}:\n{tezine[i]}\n')
```

Output (stream):

```
Tezine 1:
[[-0.11989016  0.43122906 -2.04953196  0.22985113]
 [ 0.92787304 -0.54892234 -0.39865359  0.64478691]
 [-0.06307782 -0.59573142 -0.44360679  0.5769387 ]]

Tezine 2:
[[ 0.6793587  -0.34533213 -0.23698532]
 [ 0.59931879  0.14213476  0.99715719]]


```

## Cell 28 [markdown]

### Feedforward

> **Uočimo**: Zbog jednostavnosti u svim slojevima koristimo *sigmoidnu* aktivacijsku funkciju.

## Cell 29 [code]

```python
%%add_to Network
def feedforward(self, a):
  """ Izracunaj predvidjanje mreze za dani ulaz a. """
  for b, w in zip(self.biases, self.weights):
    a = sigmoid(np.dot(w, a) + b)
  return a
```

Output: none.

## Cell 30 [markdown]

### Evaluacija

U konkretnom primjeru bavit ćemo se problemom s prošlih vježbi:
***klasifikacijom slika znamenki iz MNIST skupa podataka***

- *Izlaz* mreže za dani ulaz $x$: `self.feedforward(x)` $\in \langle0,1\rangle^{10}$ $\implies$ predviđena znamenka  `np.argmax(self.feedforward(x))`

- Točna labela $y$ one-hot kodirana $\implies$ točna znamenka je `np.argmax(y)`.

## Cell 31 [code]

```python
%%add_to Network
def evaluate(self, data):
  """ Metoda vraca broj primjera koji su dobro klasificirani. """
  results = [(np.argmax(self.feedforward(x)), np.argmax(y)) for (x, y) in data]
  return sum(int(x == y) for (x, y) in results)
```

Output: none.

## Cell 32 [markdown]

### SGD

Treniramo neuronsku mrežu koristeći *mini-batch* verziju *stohastičkog gradijentnog spusta*.

## Cell 33 [markdown]

Parametri metode `fit`:
- `training_data`: lista uređenih parova $(\boldsymbol{x}, y)$ gdje je $\boldsymbol{x}$ ulazni podatak iz skupa za treniranje, a $y$ labela tj. točna vrijednost izlaza
- `epochs`: broj epoha koji ćemo trenirati mrežu.
- `mini_batch_size`: broj podataka u mini-grupi (nakon toliko podataka ćemo ažurirati težine)
- `eta` ($\eta$): stopa učenja
- `test_data`: lista uređenih parova $(\boldsymbol{x}, y)$ gdje je $\boldsymbol{x}$ ulazni podatak iz skupa za *testiranje*, a $y$ točna vrijednost izlaza.

## Cell 34 [code]

```python
%%add_to Network
def fit(self, training_data, epochs=30, mini_batch_size=32, eta=0.1, test_data=None):
  n = len(training_data)
  print('Treniranje mreže započelo...')
  for epoch in range(epochs):
    print('\n' + '#'*50)
    print('U tijeku EPOHA {}'.format(epoch + 1))
    random.shuffle(training_data)
    mini_batches = [training_data[k:k+mini_batch_size] for k in range(0, n, mini_batch_size)]

    for mini_batch in mini_batches:
      self.SGD_update(mini_batch, eta)

    print('accuracy treniranje {1:.2f}%'.format(epoch + 1, 100.0 * self.evaluate(train_data) / n))
    if test_data:
      print('accuracy testiranje {1:.2f}%'.format(epoch + 1, 100.0 * self.evaluate(test_data) / len(test_data)))
    else:
      print('Epoha {0} gotova.'.format(epoch + 1))
```

Output: none (defined only; executed in cell 54).

## Cell 35 [markdown]

#### Ažuriranje težina

## Cell 36 [markdown]

 - **Loss** (gubitak) $L$: kvantificira pogrešku na na jednom podatku
 - **Funkcija cijene** $J$: kvantificira ukupan gubitak mreže na svim podacima
 > *prosječan gubitak na danim podacima*

## Cell 37 [markdown]

Označimo s $\boldsymbol{\theta}$ sve parametre mreža (težine i pomaci).

Način na koji se parametri ažuriraju koristeći metodu **gradijentnog spusta**:

$$ \boldsymbol{\theta}^{(k+1)}= \boldsymbol{\theta}^{(k)} - \eta \nabla_\theta J(\boldsymbol{\theta}^{(k)}; \mathcal{D}_{train})$$

npr. za  težinu $w_j$
$$w_j^{(k+1)} = w_j^{(k)}-\eta\frac{\partial J}{\partial w_j}\big(\boldsymbol{\theta}^{(k)}; \mathcal{D}_{train}\big).$$

- $\eta$ - stopa učenja

## Cell 38 [markdown]

Kod **stohastičkog gradijentnog spusta** koristi se **procjena** gradijenta $\nabla_\theta J$ izračunata na mini-grupi $\{(\boldsymbol{x}_1, y_1), \dots, (\boldsymbol{x}_m, y_m), \} \subset \mathcal{D}_{train}$

$$\hat{\boldsymbol{g}} = \frac{1}{m} \nabla_\theta \sum\limits_{i=1}^m L(\hat{y}_i, y_i).$$

## Cell 39 [code]

```python
%%add_to Network
def SGD_update(self, mini_batch, eta):
    """
    mini_batch: lista uredjenih parova (x,y) iz skupa za treniranje; x ulaz, y labela.
    eta: stopa ucenja
    """
    nabla_b = [np.zeros(b.shape) for b in self.biases]
    nabla_w = [np.zeros(w.shape) for w in self.weights]

    for x, y in mini_batch:
        delta_nabla_b, delta_nabla_w = self.backprop(x, y)                      # izracunaj gradijent

        nabla_b = [nb + dnb for nb, dnb in zip(nabla_b, delta_nabla_b)]
        nabla_w = [nw + dnw for nw, dnw in zip(nabla_w, delta_nabla_w)]

    self.weights = [w - (eta / len(mini_batch)) * nw
                    for w, nw in zip(self.weights, nabla_w)]
    self.biases = [b - (eta / len(mini_batch)) * nb
                   for b, nb in zip(self.biases, nabla_b)]
```

Output: none.

## Cell 40 [markdown]

### Propagacija pogreške unatrag (engl. *Backpropagation*)

> metoda za računanje gradijenta za svaki podatak
> - želimo dobiti smjer za taj ulazni podatak u kojem želimo "pomaknuti" parametre mreže

- postupak se zasniva na lančanom pravilu deriviranja.

<br>
<img src ='https://drive.google.com/uc?id=1ZEj86zbqPG7P1jSOEZrYoMpI2aVcT7-s' alt='graf' width='50%'>


<br><br>
<img src ='https://drive.google.com/uc?id=1w6qjhjhFnibks8-0cj801n0qIu9bDFmp' alt='gralancano pravilo' width='50%'>

[Figures: two markdown images (external Google Drive links, not cell outputs), alt text "graf" and "gralancano pravilo". Content not inspected.]

## Cell 41 [markdown]

Za one koje zanimaju detalji:
- [video1](https://www.youtube.com/watch?v=Ilg3gGewQ5U&ab_channel=3Blue1Brown)
-[video2](https://www.youtube.com/watch?v=tIeHLnjs5U8&ab_channel=3Blue1Brown)

## Cell 42 [code]

```python
%%add_to Network
def backprop(self, x, y):
    """Metoda vraca uredjeni par ``(nabla_b, nabla_w)`` koji predstavlja
    gradijente funkcije gubitka L za dani primjer (x,y).
    ``nabla_b`` i ``nabla_w`` su liste čiji su elementi arrayevi,
    slični ``self.biases`` i ``self.weights``."""

    nabla_b = [np.zeros(b.shape) for b in self.biases]
    nabla_w = [np.zeros(w.shape) for w in self.weights]

    # feedforward
    activation = x
    activations = [x]                               # lista u koju spremamo aktivacije po slojevima
    zs = []                                         # lista u koju spremamo dobivene z vrijednosti po slojevima
    for b, w in zip(self.biases, self.weights):
        z = np.dot(w, activation) + b
        zs.append(z)
        activation = sigmoid(z)
        activations.append(activation)

    # backward pass --> idemo sada od zadnjeg prema prvom sloju
    delta = (self.cost).delta(zs[-1], activations[-1], y) * sigmoid_derivacija(zs[-1])
    nabla_b[-1] = delta
    nabla_w[-1] = np.dot(delta, activations[-2].transpose())

    # Za l = 1 dobijemo zadnji sloj mreže, za l = 2 predzadnji, itd.
    for l in range(2, self.num_layers):
        z = zs[-l]
        sp = sigmoid_derivacija(z)
        delta = np.dot(self.weights[-l+1].transpose(), delta) * sp
        nabla_b[-l] = delta
        nabla_w[-l] = np.dot(delta, activations[-l-1].transpose())
    return (nabla_b, nabla_w)
```

Output: none.

## Cell 43 [markdown]

#### One-hot encoder

## Cell 44 [code]

```python
def one_hot(labela):
  x = np.zeros((10, 1))
  x[labela] = 1.0
  return x
```

Output: none.

## Cell 45 [markdown]

# Trenirajmo mrežu

## Cell 46 [code]

```python
import tensorflow as tf
```

Output: none.

## Cell 47 [code]

```python
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
```

Output (stream):

```
Downloading data from https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
[1m11490434/11490434[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 0us/step
```

(Download progress bar; MNIST loaded, 11,490,434 bytes.)

## Cell 48 [code]

```python
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0
```

Output: none.

## Cell 49 [markdown]

Transformacija podataka u prikladan oblik za treniranje mreže

## Cell 50 [code]

```python
train_data = list(zip(X_train, y_train))
train_data = [(np.reshape(x, (28*28, 1)), one_hot(y)) for x, y in train_data]
```

Output: none.

## Cell 51 [code]

```python
test_data = list(zip(X_test, y_test))
test_data = [(np.reshape(x, (28*28, 1)), one_hot(y)) for x, y in test_data]
```

Output: none.

## Cell 52 [code]

```python
mreza = Network([784, 30, 10])
```

Output: none.

## Cell 53 [code]

```python
# Vrijednosti hiperparametara
epochs = 15
mini_batch_size = 64
learning_rate = 1.0
```

Output: none.

## Cell 54 [code]

```python
time_start = time()
mreza.fit(train_data, epochs, mini_batch_size, learning_rate, test_data)
time_end = time()
time_elapsed = time_end - time_start

print('\nTreniranje je trajalo {0} sekundi ({1} sekundi po epohi)!\n'.format(f'{time_elapsed:.0f}', f'{time_elapsed / epochs:.1f}'))
print('Točnost na skupu za testiranje {0}%'.format(100.0 * mreza.evaluate(test_data) / len(test_data)))
```

Output (stream, complete, not truncated):

```
Treniranje mreže započelo...

##################################################
U tijeku EPOHA 1
accuracy treniranje 89.97%
accuracy testiranje 90.34%

##################################################
U tijeku EPOHA 2
accuracy treniranje 91.36%
accuracy testiranje 91.67%

##################################################
U tijeku EPOHA 3
accuracy treniranje 92.38%
accuracy testiranje 92.40%

##################################################
U tijeku EPOHA 4
accuracy treniranje 92.92%
accuracy testiranje 92.85%

##################################################
U tijeku EPOHA 5
accuracy treniranje 93.54%
accuracy testiranje 93.40%

##################################################
U tijeku EPOHA 6
accuracy treniranje 93.93%
accuracy testiranje 93.75%

##################################################
U tijeku EPOHA 7
accuracy treniranje 94.17%
accuracy testiranje 93.93%

##################################################
U tijeku EPOHA 8
accuracy treniranje 94.55%
accuracy testiranje 94.28%

##################################################
U tijeku EPOHA 9
accuracy treniranje 94.76%
accuracy testiranje 94.41%

##################################################
U tijeku EPOHA 10
accuracy treniranje 94.97%
accuracy testiranje 94.56%

##################################################
U tijeku EPOHA 11
accuracy treniranje 95.06%
accuracy testiranje 94.64%

##################################################
U tijeku EPOHA 12
accuracy treniranje 95.31%
accuracy testiranje 94.85%

##################################################
U tijeku EPOHA 13
accuracy treniranje 95.43%
accuracy testiranje 94.97%

##################################################
U tijeku EPOHA 14
accuracy treniranje 95.56%
accuracy testiranje 95.01%

##################################################
U tijeku EPOHA 15
accuracy treniranje 95.83%
accuracy testiranje 95.11%

Treniranje je trajalo 129 sekundi (8.6 sekundi po epohi)!

Točnost na skupu za testiranje 95.11%
```

## Cell 55 [markdown]

### Implementirajmo sada isti model u *Kerasu*

## Cell 56 [code]

```python
jedinicna_normalna = tf.keras.initializers.RandomNormal(mean=0.0, stddev=1.0, seed=7)
he_normalna = tf.keras.initializers.HeNormal(seed=7)
```

Output: none.

## Cell 57 [code]

```python
model = tf.keras.models.Sequential()

model.add(tf.keras.layers.Input(shape=(28, 28)))
model.add(tf.keras.layers.Flatten())

model.add(tf.keras.layers.Dense(30, activation='sigmoid',
                kernel_initializer=he_normalna,
                bias_initializer=jedinicna_normalna))

model.add(tf.keras.layers.Dense(10, activation='sigmoid',
                kernel_initializer=he_normalna,
                bias_initializer=jedinicna_normalna))
```

Output: none.

## Cell 58 [code]

```python
model.compile(loss='categorical_crossentropy',
              optimizer=tf.keras.optimizers.SGD(learning_rate=learning_rate),
              metrics=['accuracy'])
```

Output: none.

## Cell 59 [code]

```python
time_start = time()
povijest = model.fit(X_train,
                     tf.keras.utils.to_categorical(y_train),
                     epochs=epochs,
                     batch_size=mini_batch_size,
                     validation_data=(X_test, tf.keras.utils.to_categorical(y_test)))
time_end = time()
```

Output (stream, complete, not truncated; progress-bar characters removed for readability):

```
Epoch 1/15
938/938 3s 3ms/step - accuracy: 0.8963 - loss: 0.3576 - val_accuracy: 0.9376 - val_loss: 0.2134
Epoch 2/15
938/938 3s 3ms/step - accuracy: 0.9443 - loss: 0.1915 - val_accuracy: 0.9409 - val_loss: 0.1882
Epoch 3/15
938/938 3s 3ms/step - accuracy: 0.9542 - loss: 0.1538 - val_accuracy: 0.9535 - val_loss: 0.1497
Epoch 4/15
938/938 4s 4ms/step - accuracy: 0.9609 - loss: 0.1327 - val_accuracy: 0.9578 - val_loss: 0.1410
Epoch 5/15
938/938 4s 3ms/step - accuracy: 0.9653 - loss: 0.1183 - val_accuracy: 0.9577 - val_loss: 0.1315
Epoch 6/15
938/938 3s 3ms/step - accuracy: 0.9683 - loss: 0.1073 - val_accuracy: 0.9589 - val_loss: 0.1395
Epoch 7/15
938/938 3s 3ms/step - accuracy: 0.9707 - loss: 0.0986 - val_accuracy: 0.9622 - val_loss: 0.1246
Epoch 8/15
938/938 4s 4ms/step - accuracy: 0.9728 - loss: 0.0916 - val_accuracy: 0.9627 - val_loss: 0.1185
Epoch 9/15
938/938 3s 3ms/step - accuracy: 0.9745 - loss: 0.0854 - val_accuracy: 0.9656 - val_loss: 0.1142
Epoch 10/15
938/938 2s 3ms/step - accuracy: 0.9760 - loss: 0.0809 - val_accuracy: 0.9639 - val_loss: 0.1175
Epoch 11/15
938/938 2s 3ms/step - accuracy: 0.9775 - loss: 0.0770 - val_accuracy: 0.9638 - val_loss: 0.1181
Epoch 12/15
938/938 3s 3ms/step - accuracy: 0.9784 - loss: 0.0728 - val_accuracy: 0.9613 - val_loss: 0.1313
Epoch 13/15
938/938 5s 3ms/step - accuracy: 0.9794 - loss: 0.0686 - val_accuracy: 0.9659 - val_loss: 0.1150
Epoch 14/15
938/938 2s 3ms/step - accuracy: 0.9805 - loss: 0.0658 - val_accuracy: 0.9640 - val_loss: 0.1179
Epoch 15/15
938/938 2s 3ms/step - accuracy: 0.9814 - loss: 0.0621 - val_accuracy: 0.9659 - val_loss: 0.1172
```

## Cell 60 [code]

```python
time_elapsed = time_end - time_start
print('\nTreniranje je trajalo {0} sekundi ({1} sekundi po epohi)!\n'.format(f'{time_elapsed:.0f}', f'{time_elapsed / epochs:.1f}'))
```

Output (stream):

```
Treniranje je trajalo 46 sekundi (3.1 sekundi po epohi)!
```

## Cell 61 [code]

```python
_, test_acc = model.evaluate(X_test, tf.keras.utils.to_categorical(y_test), verbose=0)
print('Točnost na skupu za testiranje {0:.2f}%'.format(100.0 * test_acc))
```

Output (stream):

```
Točnost na skupu za testiranje 96.59%
```

## Cell 62 [markdown]

# 📝 **Zadaci za samostalan rad**
---

## Cell 63 [markdown]

### **Zadatak 1. Usporedba načina inicijalizacija težina**

Promijenite način inicijalizacije težina tako da se za incijalizaciju težina koriste navedene inicijalizacije težina:

   **(a)** jedinična normalna distribucija $X\sim \mathcal{N}(0,1)$

  **(b)** normalna distribucija $X\sim \mathcal{N}(0,\frac{1}{n_{in}})$ (**LeCun** normalna inicijalizacija).

Nacrtajte graf koji će prikazivati kako se točnost mijenja za vrijeme treniranja; na istom grafu prikažite krivulje točnosti za He normalnu inicijalizaciju i inicijalizacije  **a** i **b**.

## Cell 64 [markdown]

### **Zadatak 2. Izračun predviđanja mreže matričnim operacijama**

„Na ruke” izračunajte predviđanja neuronske mreže trenirane koristeći biblioteku **Keras** za sve primjere iz skupa za testiranje. Izračunajte točnost klasifikacije i usporedite je s rezultatom dobivenim metodom `evaluate`.


>**Što znači "na ruke"?** <br> Dohvatite naučene težine i pristranosti (*bias*) te <mark> **napišite vlastiti kod**</mark>  koji matričnim operacijama i primjenom aktivacijskih funkcija računa predviđanje mreže.


**NAPOMENA:**
*Točnost izračunata "na ruke" trebala bi se podudarati s točnošću dobivenom metodom `evaluate`, uz moguća mala odstupanja zbog numeričke preciznosti.*

## Cell 65 [code]

```python
```

Output: none. The cell is empty (no code written by the student).

## Key takeaways

**Scope:** Notebook for Exercise 4 ("Implementacija unaprijedne neuronske mreže from scratch") of the Architectures of Neural Networks course. Based on Michael Nielsen's "Neural Networks and Deep Learning". Task: MNIST digit classification with a fully connected network implemented in NumPy, then the same architecture in Keras. Cells covered: 66 (0 to 65).

**Concepts and formulas:**
- Sigmoid activation: σ(z) = 1/(1+e^(-z)); derivative σ'(z) = σ(z)(1 - σ(z)) (derivation in cell 12).
- Binary cross-entropy loss per output: L = -Σ_i [y_i log ŷ_i + (1-y_i) log(1-ŷ_i)] (cell 13). Implemented as `CrossEntropyCost` with `fn` (uses `np.nan_to_num` for numerical stability) and `delta` = a - y, which is the output-layer error when combined with a sigmoid output.
- Weight initialization (default): biases ~ N(0,1); weights ~ N(0, 2/n_in), i.e. He-normal scaled by `np.sqrt(2/x)` (cell 22-23).
- Forward pass: a^(l) = σ(W^(l) a^(l-1) + b^(l)) (cell 29).
- Evaluation: prediction = argmax of output; labels one-hot encoded, so true class = argmax(y) (cells 30-31, 44).
- SGD: mini-batch stochastic gradient descent, update θ ← θ - η·(1/m)·Σ∇L (cells 37-39). Gradient per example by backpropagation with the chain rule (cells 40-42).

**Hyperparameters:**
- NumPy network: architecture [784, 30, 10]; epochs = 15; mini_batch_size = 64; eta (learning rate) = 1.0; sigmoid activations in all layers; default init as above.
- Keras network: Input (28, 28) -> Flatten -> Dense(30, sigmoid, He-normal kernel, N(0,1) bias) -> Dense(10, sigmoid, He-normal kernel, N(0,1) bias); compiled with categorical_crossentropy and SGD(learning_rate=1.0), batch size 64, 15 epochs.
- Seeds: `RandomNormal` and `HeNormal` both use seed=7.
- Data: pixels scaled to [0,1] (divided by 255); images flattened to 784x1 column vectors.

**Results (as printed in the notebook):**
- NumPy implementation, cell 54: training accuracy went from 89.97% (epoch 1) to 95.83% (epoch 15); test accuracy from 90.34% to 95.11%. Final test accuracy 95.11%. Training time 129 s (8.6 s per epoch).
- Keras implementation, cell 59: final epoch training accuracy 98.14% (loss 0.0621), validation accuracy 96.59% (loss 0.1172). Validation accuracy rose from 93.76% (epoch 1) to 96.59% and fluctuated slightly in later epochs, peaking at 96.59% (epochs 13 and 15) and dipping to 96.13% at epoch 12. Training time 46 s (3.1 s per epoch).
- Cell 61: Keras `model.evaluate` on test set: 96.59%.
- Keras is about 2.8x faster per epoch in this run, and about 1.5 points higher on test accuracy (96.59% vs 95.11%). The notebook does not comment on this comparison.
- Observed trend: both models improve steadily; the NumPy model's train and test curves track closely (no visible overfitting). In the Keras run, val_loss rises slightly after epoch 9 while train loss keeps falling, a mild sign of overfitting.

**Notebook structure and what the author wrote:**
- The notebook contains the course-specified content: a from-scratch `Network` class with `sigmoid`, `sigmoid_derivacija`, `CrossEntropyCost`, `default_weight_initializer`, `feedforward`, `evaluate`, `fit`, `SGD_update`, `backprop`, and `one_hot`, plus the Keras model. The cell code is the adapted Nielsen code with Croatian comments.
- The student's own answers: none. Cells 63 (Zadatak 1: compare weight initializations a and b against He normal, plotting accuracy curves) and 64 (Zadatak 2: compute predictions "na ruke" with matrix operations from the Keras weights, and compare accuracy with `evaluate`) are unanswered. Cell 65 (the code cell after the tasks) is empty. No plot, no manual prediction code, and no accuracy comparison are present.

**Issues visible in the notebook code (noted, not corrected):**
- `fit` (cell 34) uses the global `train_data` instead of its `training_data` argument when computing training accuracy. Works here only because the same data is passed in.
- The print format strings use `{1}` in `'accuracy treniranje {1:.2f}%'.format(epoch + 1, ...)`. This is valid (it refers to the second argument) but the first argument is unused and the indices are confusing.
- `fit` evaluates training accuracy on the full training set after every epoch.
- Keras training log in cell 59 is the single run recorded; no hyperparameter comparison is shown.
- Cell 47 shows MNIST was downloaded at run time (Colab environment). Cell 3 installs `jdc`, which provides the `%%add_to` cell magic used in cells 23, 29, 31, 34, 39 and 42 to add methods to `Network`.
