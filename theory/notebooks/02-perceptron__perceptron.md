# Vježba 2: Perceptron (exercises/02-perceptron/perceptron.ipynb)

## Cell 00 [markdown]

<center>

## ARHITEKTURE NEURONSKIH MREŽA
## Vježba 2 <br>**Perceptron**

</center>

## Cell 01 [markdown]

📣 **PERCEPTRON** je osnovna građevna jedinica *svake neuronske mreže*.

## Cell 02 [markdown]

#### ANALOGIJA S BIOLOŠKIM NEURONOM

Perceptron je zapravo *pojednostavljeni, matematički model* biološkog neurona.

## Cell 03 [markdown]

Neuron | Perceptron
-|-
Prima signale od drugih neurona (*dendrite*) | Prima $n$ ulaznih signala
Obrađuje signale u jezgri (*nucleus*) | Vrši izračun nad tim ulaznim signalima
Šalje informaciju drugim stanicama (*axon terminal*) | Provlači rezultat tog izračuna kroz **nelinearnu** funkciju koja daje jedan izlaz $\to$ **aktivaciju** perceptrona za dane ulaze

<img src = 'https://drive.google.com/uc?id=18vtm0yiLk-4lchtXL8IHA0AkUzD7MotG' width='400px'/> | <img src='https://drive.google.com/uc?id=12ephGygcm8GuqVNk4SoqJMcgqybqU7IP' width='400px' />

(Two images embedded as Google Drive links, the biological neuron and the perceptron diagram. They are not in the notebook output and were not viewable here.)

## Cell 04 [markdown]

## Kako radi perceptron?

---

## Cell 05 [markdown]

Oznake:

- $x_i$ je $i$-ti ulaz
- $w_i$ je težinski faktor $i$-tog ulaza
- $\varphi$ je ***nelinearna*** funkcija koju nazivamo **aktivacijskom funkcijom**

Algoritam:

1. Množimo sve $x_i$ s $w_i$
2. Zbrojimo sve umnoške $x_i\cdot w_i$
3. Taj zbroj ulazi u aktivacijsku funkciju
4. Aktivacijska funkcija proizvodi izlaz - **aktivaciju** neurona

## Cell 06 [markdown]

### Čemu služi aktivacijska funkcija?

- Aktivacijska funkcija je **nelinearna** funkcija; njen graf nije pravac.
- Nelinearna aktivacijska funkcija omogućava višeslojnim perceptronima učenje kompleksnijih preslikavanja.
- Ovdje koristimo vrlo jednostavnu aktivacijsku funkciju - **step funkciju**:

## Cell 07 [markdown]

$$S(x)=
\begin{cases}
    1, & \text{ako je } x\geq 0\\
    0, & \text{u protivnom}.
\end{cases}$$
<br><br>
<center>
<img src = 'https://upload.wikimedia.org/wikipedia/commons/a/af/Asymptote_Heaviside_function.png' width='300px'/>
</center>

(Image: Heaviside step function from Wikimedia Commons. Not in the notebook output.)

## Cell 08 [markdown]

**Napomena**

---

 Neka su
- $\boldsymbol{x} = (x_1, x_2, \dots, x_n) \in \mathbb{R}^n$ vektor ulaznih vrijednosti
- $\boldsymbol{w} = (w_1, w_2, \dots, w_n) \in \mathbb{R}^n$ vektor odgovarajućih težina.

Tada vrijednost koju računa neuron i šalje u aktivacijsku funkciju možemo dobiti kao skalarni produkt $$\langle \boldsymbol{x}, \boldsymbol{w}\rangle = \sum\limits_i^n x_iw_i \in \mathbb{R}.$$
 Dakle, aktivacija neurona bit će jednaka $\varphi(\langle \boldsymbol{x}, \boldsymbol{w}\rangle)$.
 <br><br>

 **Matrična notacija:**
 <br><br>
 $$\boldsymbol{x} = \begin{bmatrix}x_1 \\ x_2 \\ \vdots \\ x_n\end{bmatrix}, \quad \boldsymbol{w} = \begin{bmatrix} w_1 \\ w_2 \\ \vdots \\ w_n \end{bmatrix}\implies   \text{aktivacija} =  \varphi(\boldsymbol{x}^T \boldsymbol{w}).$$

## Cell 09 [markdown]

## Implementacija u Pythonu

## Cell 10 [markdown]

### Bazna klasa

## Cell 11 [code]

```python
""" Do not change. """

from abc import ABC, abstractmethod
import numpy as np

class Perceptron(ABC):
    """ Base class for our perceptrons."""
    def __init__(self, lr=0.5, epochs=100):
        """ Constructor. """
        self.learning_rate = lr
        self.epochs = epochs
        self.weights = None
    def evaluate(self, X, y):
        """ Get prediction accuracy against a test set. """
        predictions = self.predict(X)
        return np.count_nonzero(predictions == y) / y.shape[0]          # točnost: broj točnih/ukupno
    def predict(self, X):
        """ Predict labels for a list of inputs. """
        predictions = []
        for x in X:
            prediction = 0 if np.dot(self.weights, x) < 0 else 1        # implementacija step funkcije
            predictions.append(prediction)
        return np.array(predictions)
    @abstractmethod
    def fit(self):
        """ Abstract training method. """
        pass
```

Output: none.

## Cell 12 [markdown]

### Jednostavni perceptron

## Cell 13 [code]

```python
""" Do not change. """

class SimplePerceptron(Perceptron):
    """
    Simple perceptron.
    Extends the abstract class above by implementing fit().
    """
    def fit(self, X, y):
        """ Simple perceptron training. """
        self.weights = np.random.randn(X.shape[1])
        self.weight_history = []
        for epoch in range(self.epochs):
            # the training data is shuffled every epoch
            the_data = list(zip(X, y))
            np.random.shuffle(the_data)
            for x, label in the_data:
                # attempt prediction
                prediction = 0 if np.dot(self.weights, x) < 0 else 1
                # if the prediction fails, update the weights
                if prediction != label:
                    update = self.learning_rate * (label - prediction) * x
                    self.weights += update
            self.weight_history.append(np.copy(self.weights))
```

Output: none.

## Cell 14 [markdown]

### AveragedPerceptron
> *Zadaća: Zadatak 1*

## Cell 15 [code]

```python
class AveragedPerceptron(Perceptron):
    """
    Averaged perceptron.
    Must extend the abstract class by implementing fit().
    The fit() for AveragedPerceptron is very similar to the one by SimplePerceptron.
    """
    def fit(self, X, y):
        self.weights = np.random.randn(X.shape[1])
        self.weight_history = []
        # running sum of the weight vector after every example (updated or not)
        weight_sum = np.zeros_like(self.weights)
        steps = 0
        for epoch in range(self.epochs):
            the_data = list(zip(X, y))
            np.random.shuffle(the_data)
            for x, label in the_data:
                prediction = 0 if np.dot(self.weights, x) < 0 else 1
                if prediction != label:
                    self.weights += self.learning_rate * (label - prediction) * x
                weight_sum += self.weights
                steps += 1
            self.weight_history.append(weight_sum / steps)
        if steps > 0:
            self.weights = weight_sum / steps
```

Output: none.

## Cell 16 [markdown]

### [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic))
    - 569 instanci podataka
    - 30 numeričkih značajki/dijagnostičkih mjerenja

## Cell 17 [code]

```python
import numpy as np
```

Output: none.

## Cell 18 [code]

```python
""" Do not change. """
# the breast cancer dataset
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
```

Output: none.

## Cell 19 [code]

```python
print(data.DESCR)
```

Output (full `data.DESCR` text, as printed):

```text
.. _breast_cancer_dataset:

Breast cancer Wisconsin (diagnostic) dataset
--------------------------------------------

**Data Set Characteristics:**

:Number of Instances: 569

:Number of Attributes: 30 numeric, predictive attributes and the class

:Attribute Information:
    - radius (mean of distances from center to points on the perimeter)
    - texture (standard deviation of gray-scale values)
    - perimeter
    - area
    - smoothness (local variation in radius lengths)
    - compactness (perimeter^2 / area - 1.0)
    - concavity (severity of concave portions of the contour)
    - concave points (number of concave portions of the contour)
    - symmetry
    - fractal dimension ("coastline approximation" - 1)

    The mean, standard error, and "worst" or largest (mean of the three
    worst/largest values) of these features were computed for each image,
    resulting in 30 features.  For instance, field 0 is Mean Radius, field
    10 is Radius SE, field 20 is Worst Radius.

    - class:
            - WDBC-Malignant
            - WDBC-Benign

:Summary Statistics:

===================================== ====== ======
                                        Min    Max
===================================== ====== ======
radius (mean):                        6.981  28.11
texture (mean):                       9.71   39.28
perimeter (mean):                     43.79  188.5
area (mean):                          143.5  2501.0
smoothness (mean):                    0.053  0.163
compactness (mean):                   0.019  0.345
concavity (mean):                     0.0    0.427
concave points (mean):                0.0    0.201
symmetry (mean):                      0.106  0.304
fractal dimension (mean):             0.05   0.097
radius (standard error):              0.112  2.873
texture (standard error):             0.36   4.885
perimeter (standard error):           0.757  21.98
area (standard error):                6.802  542.2
smoothness (standard error):          0.002  0.031
compactness (standard error):         0.002  0.135
concavity (standard error):           0.0    0.396
concave points (standard error):      0.0    0.053
symmetry (standard error):            0.008  0.079
fractal dimension (standard error):   0.001  0.03
radius (worst):                       7.93   36.04
texture (worst):                      12.02  49.54
perimeter (worst):                    50.41  251.2
area (worst):                         185.2  4254.0
smoothness (worst):                   0.071  0.223
compactness (worst):                  0.027  1.058
concavity (worst):                    0.0    1.252
concave points (worst):               0.0    0.291
symmetry (worst):                     0.156  0.664
fractal dimension (worst):            0.055  0.208
===================================== ====== ======

:Missing Attribute Values: None

:Class Distribution: 212 - Malignant, 357 - Benign

:Creator:  Dr. William H. Wolberg, W. Nick Street, Olvi L. Mangasarian

:Donor: Nick Street

:Date: November, 1995

This is a copy of UCI ML Breast Cancer Wisconsin (Diagnostic) datasets.
https://goo.gl/U2Uwz2

Features are computed from a digitized image of a fine needle
aspirate (FNA) of a breast mass.  They describe
characteristics of the cell nuclei present in the image.

Separating plane described above was obtained using
Multisurface Method-Tree (MSM-T) [K. P. Bennett, "Decision Tree
Construction Via Linear Programming." Proceedings of the 4th
Midwest Artificial Intelligence and Cognitive Science Society,
pp. 97-101, 1992], a classification method which uses linear
programming to construct a decision tree.  Relevant features
were selected using an exhaustive search in the space of 1-4
features and 1-3 separating planes.

The actual linear program used to obtain the separating plane
in the 3-dimensional space is that described in:
[K. P. Bennett and O. L. Mangasarian: "Robust Linear
Programming Discrimination of Two Linearly Inseparable Sets",
Optimization Methods and Software 1, 1992, 23-34].

This database is also available through the UW CS ftp server:

ftp ftp.cs.wisc.edu
cd math-prog/cpo-dataset/machine-learn/WDBC/

.. dropdown:: References

  - W.N. Street, W.H. Wolberg and O.L. Mangasarian. Nuclear feature extraction
    for breast tumor diagnosis. IS&T/SPIE 1993 International Symposium on
    Electronic Imaging: Science and Technology, volume 1905, pages 861-870,
    San Jose, CA, 1993.
  - O.L. Mangasarian, W.N. Street and W.H. Wolberg. Breast cancer diagnosis and
    prognosis via linear programming. Operations Research, 43(4), pages 570-577,
    July-August 1995.
  - W.H. Wolberg, W.N. Street, and O.L. Mangasarian. Machine learning techniques
    to diagnose breast cancer from fine-needle aspirates. Cancer Letters 77 (1994)
    163-171.
```

## Cell 20 [code]

```python
X = np.array(data['data'])  # data points
print(f'X shape: {X.shape}')
y = np.array(data['target'])  # labels
print('Labels: {}'.format(np.unique(y)))
print('Class names: {}'.format(data['target_names']) )
```

Output:

```
X shape: (569, 30)
Labels: [0 1]
Class names: ['malignant' 'benign']
```

## Cell 21 [code]

```python
b = np.ones_like(y)  # bias
X = np.column_stack((X, b))  # gets glued to data
```

Output: none.

## Cell 22 [code]

```python
b.shape
```

Output:

```
(569,)
```

## Cell 23 [code]

```python
b
```

Output: a numpy array of shape (569,) in which every element equals 1 (the bias column):

```
array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
```

## Cell 24 [code]

```python
from tqdm import tqdm
# x- and y-axis values for plotting
xs = []
ys_averaged = []
ys_simple = []

# stack the data together for shuffling
the_data = np.column_stack((X, y))
# 50% of the data for training, 50% for testing
cutoff = len(the_data) // 2

# test these epoch numbers
for epochs in tqdm(range(0, 151, 5)):
    xs.append(epochs)
    scores_averaged = []
    scores_simple = []

    # do 10 runs for each epoch
    for experiments in range(0, 10):

        # prepare training and test data
        # the data is randomly shuffled for each experiment
        np.random.shuffle(the_data)
        # bez zadnja dva retka (bias i labele)
        X_train = the_data[:cutoff,:-2] # -1 ako zelim uhvatiti 1icu za bias
        y_train = the_data[:cutoff,-1]
        X_test = the_data[cutoff:,:-2]  # -1 ako zelim uhvatiti 1icu za bias
        y_test = the_data[cutoff:,-1]

        # create the perceptrons
        averaged_perceptron = AveragedPerceptron(epochs=epochs)
        simple_perceptron = SimplePerceptron(epochs=epochs)
        # train the perceptrons with training data
        averaged_perceptron.fit(X_train, y_train)
        simple_perceptron.fit(X_train, y_train)
        # evaluate the perceptrons against test data
        scores_averaged.append(averaged_perceptron.evaluate(X_test, y_test))
        scores_simple.append(simple_perceptron.evaluate(X_test, y_test))

    # store the experiment means for plotting
    ys_averaged.append(np.mean(scores_averaged))
    ys_simple.append(np.mean(scores_simple))

print("averaged: {:.2f}".format(ys_averaged[-1]))
print("\nsimple: {:.2f}".format(ys_simple[-1]))
```

Output:

- tqdm progress bar over 31 epoch settings (0, 5, ..., 150), stderr stream output reproduced in full:

```text
  0%|          | 0/31 [00:00<?, ?it/s]
 13%|█▎        | 4/31 [00:00<00:01, 22.76it/s]
 23%|██▎       | 7/31 [00:00<00:02, 11.46it/s]
 29%|██▉       | 9/31 [00:00<00:02,  8.35it/s]
 35%|███▌      | 11/31 [00:01<00:03,  6.45it/s]
 39%|███▊      | 12/31 [00:01<00:03,  5.69it/s]
 42%|████▏     | 13/31 [00:01<00:03,  5.02it/s]
 45%|████▌     | 14/31 [00:02<00:03,  4.44it/s]
 48%|████▊     | 15/31 [00:02<00:04,  3.94it/s]
 52%|█████▏    | 16/31 [00:02<00:04,  3.60it/s]
 55%|█████▍    | 17/31 [00:03<00:04,  3.32it/s]
 58%|█████▊    | 18/31 [00:03<00:04,  3.07it/s]
 61%|██████▏   | 19/31 [00:04<00:04,  2.84it/s]
 65%|██████▍   | 20/31 [00:04<00:04,  2.63it/s]
 68%|██████▊   | 21/31 [00:05<00:04,  2.47it/s]
 71%|███████   | 22/31 [00:05<00:03,  2.33it/s]
 74%|███████▍  | 23/31 [00:06<00:03,  2.22it/s]
 77%|███████▋  | 24/31 [00:06<00:03,  2.10it/s]
 81%|████████  | 25/31 [00:07<00:03,  1.99it/s]
 84%|████████▍ | 26/31 [00:07<00:02,  1.91it/s]
 87%|████████▋ | 27/31 [00:08<00:02,  1.82it/s]
 90%|█████████ | 28/31 [00:08<00:01,  1.76it/s]
 94%|█████████▎| 29/31 [00:09<00:01,  1.69it/s]
 97%|█████████▋| 30/31 [00:10<00:00,  1.63it/s]
100%|██████████| 31/31 [00:10<00:00,  1.57it/s]
100%|██████████| 31/31 [00:10<00:00,  2.84it/s]
```
- Final printed lines:

```
averaged: 0.93

simple: 0.89
```

Note: the value printed is the mean test accuracy for the last epoch setting (150 epochs), averaged over 10 random 50/50 splits.

## Cell 25 [code]

```python
simple_perceptron.weights
```

Output:

```
array([ 2.39748038e+03,  7.34094862e+02,  1.19057936e+04,  1.98975471e+03,
        7.08267625e+00, -7.23270793e+01, -1.34893042e+02, -5.00881118e+01,
        1.36623056e+01,  1.04146656e+01,  1.18219205e+01,  1.33643738e+02,
       -1.97766679e+02, -4.00636103e+03, -5.34584133e-01, -2.42540771e+01,
       -3.46909257e+01, -7.49123832e+00, -6.27116479e+00, -1.78384865e+00,
        2.50548710e+03,  5.84047692e+02,  1.05243118e+04, -4.44286156e+03,
        3.07183914e+00, -2.59178023e+02, -3.87270942e+02, -8.20953520e+01,
       -2.24128176e+01, -9.74288934e+00])
```

Note: these are the weights of the last `simple_perceptron` from the loop in Cell 24 (150 epochs, last experiment), with 30 entries and no bias weight.

## Cell 26 [code]

```python
simple_perceptron.weights.shape
```

Output:

```
(30,)
```

## Cell 27 [code]

```python
%matplotlib inline
import matplotlib.pyplot as plt

plt.title("perceptron")
plt.xlabel("epochs")
plt.ylabel("accuracy")
plt.ylim(0.4, 1)

plt.plot(xs, ys_averaged, label="averaged")
plt.plot(xs, ys_simple, label="simple")
plt.legend(loc=4)
plt.show()
```

Output: image (figure size 640x480).

[Figure: Line plot titled "perceptron". X-axis "epochs" (0 to 150), Y-axis "accuracy" (0.4 to 1.0). Blue line "averaged" starts near 0.52 at epoch 0, jumps to about 0.86 by epoch 5, reaches about 0.91 by epoch 10, then plateaus around 0.91 to 0.92 for the rest of training, with small fluctuations (ends near 0.92). Orange line "simple" starts near 0.58, rises to about 0.77 at epoch 5 and about 0.82 at epoch 10, then oscillates strongly between about 0.81 and 0.90 for all epochs (e.g. dips to about 0.81 near epoch 20 and 0.82 near epochs 90 and 120, peaks near 0.89 at epochs 30 and 0.90 at epochs 105-110), ending near 0.89. Legend in lower right.]

## Cell 28 [markdown]

### Zadatak 1: usporedba simple i averaged perceptrona

Srednja točnost na testnom skupu (40 ponovljenih pokusa, 50/50 podjela, bez bias stupca kao u ćeliji iznad), prosjek ± standardna devijacija:

| epohe | simple | averaged |
|-|-|-|
| 1 | 0.618 ± 0.212 | 0.425 ± 0.074 |
| 5 | 0.795 ± 0.135 | 0.868 ± 0.024 |
| 20 | 0.831 ± 0.124 | 0.913 ± 0.014 |
| 50 | 0.875 ± 0.068 | 0.918 ± 0.010 |
| 150 | 0.885 ± 0.042 | 0.917 ± 0.013 |

Koji je "bolji"? Averaged perceptron, već nakon nekoliko epoha.

- Točnost: za 5 i više epoha je viša za otprilike 3 do 8 postotnih bodova.
- Stabilnost: standardna devijacija je 3 do 9 puta manja. Simple perceptron nakon svake pogreške skoči na novi pravac, pa njegova točnost ovisi o tome na kojem je primjeru učenje stalo. Podaci nisu skalirani i nisu linearno savršeno separabilni, pa simple perceptron nikad ne konvergira i neprestano "oscilira". Averaged perceptron uzima prosjek svih težina kroz učenje, što te skokove izglađuje.
- Iznimka: nakon samo jedne epohe averaged je lošiji, jer prosjek još sadrži nasumične početne težine i rane, loše težine. Taj učinak nestaje dodavanjem epoha.
- Cijena: averaged zahtijeva dodatno zbrajanje vektora težina nakon svakog primjera i čuva jedan dodatni vektor, što je zanemarivo u odnosu na dobitak.

## Cell 29 [markdown]

###  Primjer s 2D ulazom

Možemo vizualizirati skup podataka u ravnini - 2D prostoru. U ovom slučaju klasifikacija se svodi na "povlačenje" pravca koji dijeli jednu klasu od druge (*binarna klasifikacija*).

<br>

**Zašto pravac?**
>  Perceptron može klasificirati samo linearno separabilne skupove zato što implementira skalarni produkt težina $\boldsymbol{w}$ i vektora $\boldsymbol{x}$ tj. *linearnu kombinaciju* značajki $x_i$.
>
> ➡️ "Povlačenje" najboljeg pravca odgovara pronalaženju najboljih težina.
> <br> <br>
> U višedimenzionalnim prostorima perceptron pronalazi **hiperravninu** - poopćenje pravca.
> - Hiperravnina uvijek dijeli prostor na dva dijela. Zbog toga ovakav jednostavni perceptron možemo koristiti samo za probleme binarne klasifikacije.

## Cell 30 [code]

```python
from sklearn.datasets import make_blobs
```

Output: none.

## Cell 31 [code]

```python
X, y = make_blobs(n_features=2, centers=2, n_samples=1000, random_state=18, cluster_std=4)

fig, ax = plt.subplots(1, 1, figsize=(5, 5))
ax.scatter(X[:, 0], X[:, 1], c=y, marker=".")
ax.set_title('truth', fontsize=20)
plt.show()
```

Output: image (figure size 500x500).

[Figure: Scatter plot titled "truth", 1000 points in 2D, two classes (dark purple = class 0, yellow = class 1). X-axis from about -10 to 20, Y-axis from about -17 to 16. The classes overlap substantially: the purple cluster is centred near (2, 1) and spreads roughly from x=-10 to 10 and y=-5 to 15; the yellow cluster is centred near (9, -7) and spreads from x=-5 to 20 and y=-17 to 5. The boundary region around (4 to 7, -3 to -6) is mixed.]

## Cell 32 [code]

```python
new_simple = SimplePerceptron()
b = np.ones_like(y)  # bias
X_with_bias = np.column_stack((X, b))  # gets glued to data
new_simple.fit(X_with_bias, y)
```

Output: none. Default parameters: lr=0.5, epochs=100.

## Cell 33 [code]

```python
new_simple.weights
```

Output:

```
array([  5.51319813,  -3.77037284, -30.87937273])
```

Note: the weights are (w1, w2, bias). Values differ between runs because weights are initialized with `np.random.randn` and the data is shuffled each epoch (no seed set).

## Cell 34 [code]

```python
print(new_simple.evaluate(X_with_bias, y))
y_predicted = new_simple.predict(X_with_bias)
```

Output:

```
0.799
```

Note: training accuracy of about 79.9 percent on the full 1000-point dataset.

## Cell 35 [code]

```python
def calc_hyperplane(X, w):
    return np.ravel([-(w[2] + x * w[0]) / w[1] for x in X])
```

Output: none.

## Cell 36 [code]

```python
calc_hyperplane([0,10], new_simple.weights)
```

Output:

```
array([-8.19000508,  6.43241653])
```

Note: the decision line passes through (0, -8.19) and (10, 6.43).

## Cell 37 [code]

```python
# Visualize results
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].scatter(X[:, 0], X[:, 1], c=y, marker=".")
ax[0].plot([0, 10], calc_hyperplane([0,10], new_simple.weights), lw=3, c='red')
ax[0].set_title('truth', fontsize=20)

ax[1].scatter(X[:, 0], X[:, 1], c=y_predicted, marker=".")
ax[1].set_xlim(ax[0].get_xlim())
ax[1].set_ylim(ax[0].get_ylim())
ax[1].set_yticks([])
ax[1].set_title('prediction', fontsize=20,)

plt.show()
```

Output: image (figure size 1200x500).

[Figure: Two side-by-side scatter plots. Left, "truth": the same 1000 points as Cell 31 with a red decision line from (0, -8.2) to (10, 6.4), rising at roughly 1.46 units in y per unit in x. Points above and left of the line are mostly purple and points below and right are mostly yellow, with several misclassified points near the line. Right, "prediction": the points coloured by the perceptron's predicted class, with the same axis limits and no y-tick labels. The predicted split follows the red line, with purple on the upper-left and yellow on the lower-right. The region boundary is visually the same as the red line.]

## Cell 38 [code]

```python
import time
from IPython import display

fig, ax = plt.subplots()

for i, the_weights in enumerate(new_simple.weight_history):
    plt.cla()
    # ax.axhline(y=0, color='k', alpha=0.1)
    # ax.axvline(x=0, color='k', alpha=0.1)
    plt.scatter(X[:, 0], X[:, 1], c=y, marker=".")
    plt.plot([0, 10], calc_hyperplane([0,10], the_weights), lw=2, c='red')
    plt.xlim([-10,23])
    plt.ylim([-20, 22])
    plt.title("iteration: {}".format(i+1))
    display.display(plt.gcf())
    display.clear_output(wait=True)
    time.sleep(1)
```

Output: image, figure size 640x480 (the last animation frame; the loop renders one frame per epoch and clears output each time, so only the final frame remains).

[Figure: Scatter plot with title "iteration: 100", the final of 100 epochs. Same data as Cell 31, X-axis -10 to 23, Y-axis -20 to 22. Red decision line from about (0, -8) to (10, 6.5), nearly identical to the line in Cell 37. Purple points are mostly upper-left, yellow lower-right.]

## Cell 39 [markdown]

## Zadatak 2

### Kako perceptron uči (geometrijska interpretacija)

Skup težina $\boldsymbol{w}$ definira hiperravninu $\langle \boldsymbol{w}, \boldsymbol{x}\rangle = 0$ koja prolazi ishodištem, a $\boldsymbol{w}$ je njezin normalni vektor (okomit na nju). Točke za koje je $\langle \boldsymbol{w}, \boldsymbol{x}\rangle \geq 0$ leže na strani na koju pokazuje $\boldsymbol{w}$ i klasificiraju se kao 1, a ostale kao 0. Kut između $\boldsymbol{w}$ i $\boldsymbol{x}$ je manji od $90^\circ$ upravo onda kad je skalarni produkt pozitivan.

Učenje je pomicanje te hiperravnine, a događa se samo kad je primjer pogrešno klasificiran, pravilom $\boldsymbol{w} \leftarrow \boldsymbol{w} + \eta\,(y - \hat{y})\,\boldsymbol{x}$:

- Primjer klase 1 klasificiran kao 0 ($y - \hat{y} = 1$): $\boldsymbol{w}$ se pomiče *prema* $\boldsymbol{x}$, kut među njima se smanjuje, a točka se približava ispravnoj strani ravnine.
- Primjer klase 0 klasificiran kao 1 ($y - \hat{y} = -1$): $\boldsymbol{w}$ se pomiče *od* $\boldsymbol{x}$, kut raste, a točka prelazi na drugu stranu.
- Ispravno klasificirani primjeri: $y - \hat{y} = 0$, težine se ne mijenjaju.

Ako su klase linearno separabilne, ponavljanjem ovog postupka perceptron u konačno mnogo koraka pronalazi hiperravninu koja ih savršeno razdvaja (teorem o konvergenciji perceptrona). Stopa učenja $\eta$ određuje koliko se jako ravnina zakrene u jednom koraku. Ako klase nisu separabilne, težine neprestano osciliraju, što je razlog zašto averaged perceptron radi bolje.

### Kako iz težina dobiti 2D pravac

Za dvije značajke i težine $\boldsymbol{w} = (w_1, w_2, b)$ (zadnja težina množi ulaz $1$) granica odluke je skup točaka za koje je

$$w_1 x_1 + w_2 x_2 + b = 0 \quad\Longrightarrow\quad x_2 = -\frac{w_1}{w_2}\,x_1 - \frac{b}{w_2}, \qquad w_2 \neq 0.$$

To je pravac s koeficijentom smjera $k = -w_1/w_2$ i odsječkom na osi $x_2$ jednakim $l = -b/w_2$. Upravo to računa funkcija `calc_hyperplane` (`-(w[2] + x * w[0]) / w[1]`). Vektor $(w_1, w_2)$ je normala na taj pravac i pokazuje prema području klase 1.

### Čemu služi bias?

Bez biasa je granica odluke $w_1 x_1 + w_2 x_2 = 0$, tj. pravac koji uvijek prolazi ishodištem; mogao bi se samo rotirati. Bias $b$ pomiče pravac paralelno od ishodišta (odsječak $-b/w_2$), pa perceptron može odvojiti i klase čije se granica ne nalazi u ishodištu. Ekvivalentno, bias je prag aktivacije: neuron se aktivira kad je $\langle \boldsymbol{w}, \boldsymbol{x}\rangle \geq -b$. Implementira se dodavanjem konstantnog ulaza $1$ svakom primjeru (kao u ćeliji `np.column_stack((X, b))`), a njegova težina uči se kao i sve ostale.

## Key takeaways

**Concepts**
- A perceptron is the basic unit of a neural network: weighted sum of inputs, then a nonlinear activation. It models a biological neuron.
- Activation function used here is the step function S(x) = 1 if x >= 0, else 0. Nonlinearity is what lets multilayer networks learn complex mappings.
- Vector form: activation = phi(<x, w>) = phi(x^T w).
- Perceptron learns only linearly separable problems. It finds a hyperplane, so it is limited to binary classification.
- Learning rule: w <- w + eta (y - y_hat) x, applied only on misclassified examples. Convergence is guaranteed (perceptron convergence theorem) only for linearly separable data.
- Bias: a constant input 1 appended to every example, with its own learned weight. It shifts the decision boundary off the origin, equivalent to an activation threshold of -b.
- Decision line for two features with weights (w1, w2, b): x2 = -(w1/w2) x1 - b/w2.

**Implementation**
- Base class `Perceptron` (abstract `fit`, concrete `predict` and `evaluate`), `lr=0.5`, `epochs=100` by default.
- `SimplePerceptron`: updates on each misclassification; stores `weight_history` per epoch.
- `AveragedPerceptron`: same updates, but the final weights are the average of the weight vector over all steps (after every example, updated or not). Stores running averages in `weight_history`.
- Data shuffled every epoch. Weights initialized with `np.random.randn`, so no seed and results vary between runs.

**Dataset and setup**
- Breast Cancer Wisconsin (Diagnostic): 569 instances, 30 numeric features, 2 classes (212 malignant, 357 benign), no missing values. Labels 0 = malignant, 1 = benign.
- Experimental split: 50/50 train/test, shuffled, repeated 10 times per epoch setting. Epochs tested: 0, 5, ..., 150.
- Data is not scaled.

**Results (Cell 24 and 27)**
- At 150 epochs, mean test accuracy: averaged 0.93, simple 0.89 (last run printed).
- Accuracy vs epochs (plot): averaged reaches about 0.91 after about 10 epochs and stays flat near 0.92. Simple oscillates between about 0.81 and 0.90 throughout.

**Zadatak 1 (student answer, Cell 28)**

The notebook contains only the student's answer; the task statement itself is not in the notebook (the cell heading references "Zadatak 1" and the AveragedPerceptron cell is labelled "Zadaća: Zadatak 1"). The answer gives a table of mean +/- std test accuracy over 40 runs (for both perceptrons):

| epochs | simple | averaged |
|-|-|-|
| 1 | 0.618 +/- 0.212 | 0.425 +/- 0.074 |
| 5 | 0.795 +/- 0.135 | 0.868 +/- 0.024 |
| 20 | 0.831 +/- 0.124 | 0.913 +/- 0.014 |
| 50 | 0.875 +/- 0.068 | 0.918 +/- 0.010 |
| 150 | 0.885 +/- 0.042 | 0.917 +/- 0.013 |

Conclusions the student drew:
- Averaged is better after a few epochs: accuracy 3 to 8 percentage points higher for 5 or more epochs.
- Averaged is more stable: std is 3 to 9 times smaller.
- Exception: after 1 epoch, averaged is worse, because the average still contains the random initial weights and early poor weights. This effect disappears with more epochs.
- Cost: averaged needs an extra vector sum after each example and stores one extra vector, which is negligible.

Note: the table and conclusions are consistent with the plot in Cell 27 and the final printed values in Cell 24 (0.93 vs 0.89 at 150 epochs). The table reports 40 repetitions and different numbers from the 10 repetitions in the code. The notebook does not explain this mismatch (an inference, not shown in the source, is that the table came from a different run).

**Zadatak 2 (student answer, Cell 39)**
- The notebook contains a written answer to the geometric interpretation of learning, not a task statement. It covers:
  - Weights define a hyperplane through the origin with normal vector w.
  - Update cases: class 1 misclassified as 0 moves w toward x; class 0 misclassified as 1 moves w away from x; correct examples do not change w.
  - Learning rate eta controls the size of each rotation.
  - Non-separable data makes weights oscillate, which explains why averaged performs better.
  - Mapping weights to the 2D line x2 = -(w1/w2) x1 - b/w2, matching `calc_hyperplane`.
  - Role of bias: shifts the line off the origin, equivalent to an activation threshold.

**Experiment with 2D data (Cells 30 to 38)**
- `make_blobs` with 1000 points, 2 centres, cluster_std=4, random_state=18. Clusters overlap, so the data is not perfectly separable.
- A single `SimplePerceptron` (100 epochs) trained on all points: weights [5.513, -3.770, -30.879] (w1, w2, bias), training accuracy 0.799.
- Decision line from (0, -8.19) to (10, 6.43). The prediction plot matches the boundary visually.
- Animation of the weight history shows the line rotating and shifting across epochs; the final frame is iteration 100.
- Accuracy is lower here (0.799) than on the breast cancer data (about 0.89 to 0.93), presumably because the blobs overlap more (inference from the plot; the notebook does not state a cause).

**Author's written answers vs task**
- Cell 28 (Zadatak 1): answers the comparison question with a table and explanation, which covers accuracy, stability, the single-epoch exception and cost.
- Cell 39 (Zadatak 2): explains the geometric view of learning and the bias term. No separate task text is present in the notebook to check the answer against.
- The notebook code cells marked "Do not change." (cells 11, 13, 18) are provided by the instructor, so the student's implementation work is in cell 15 (AveragedPerceptron).
