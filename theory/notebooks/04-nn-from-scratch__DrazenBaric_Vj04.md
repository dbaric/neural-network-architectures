# Vježba 4: Neural network from scratch (Drazen Baric)

Source: `exercises/04-nn-from-scratch/DrazenBaric_Vj04.ipynb` (16 cells, 0 to 15). Task text and student comments are in Croatian and are kept as written.

## Cell 00 [markdown]

```markdown
# Vježba 4: *Zadatak za samostalan rad*


> Drazen Baric
```

## Cell 01 [code]

```python
import numpy as np
import random
import matplotlib.pyplot as plt
import tensorflow as tf
```

Output (stream, error):

```
A module that was compiled using NumPy 1.x cannot be run in
NumPy 2.2.6 as it may crash. To support both 1.x and 2.x
versions of NumPy, modules must be compiled with NumPy 2.0.
Some module may need to rebuild instead e.g. with 'pybind11>=2.12'.

If you are a user of the module, the easiest solution will be to
downgrade to 'numpy<2' or try to upgrade the affected module.
We expect that some modules will need time to support NumPy 2.

Traceback (most recent call last):  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/ipykernel_launcher.py", line 18, in <module>
    app.launch_new_instance()
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/traitlets/config/application.py", line 1075, in launch_instance
    app.start()
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/ipykernel/kernelapp.py", line 739, in start
    self.io_loop.start()
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/tornado/platform/asyncio.py", line 205, in start
    self.asyncio_loop.run_forever()
  File "/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/asyncio/base_events.py", line 639, in run_forever
    self._run_once()
  File "/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/asyncio/base_events.py", line 1985, in _run_once
    handle._run()
  File "/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/asyncio/events.py", line 88, in _run
    self._context.run(self._callback, *self._args)
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/ipykernel/kernelbase.py", line 545, in dispatch_queue
    await self.process_one()
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/ipykernel/kernelbase.py", line 534, in process_one
    await dispatch(*args)
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/ipykernel/kernelbase.py", line 437, in dispatch_shell
    await result
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/ipykernel/ipkernel.py", line 362, in execute_request
    await super().execute_request(stream, ident, parent)
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/ipykernel/kernelbase.py", line 778, in execute_request
    reply_content = await reply_content
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/ipykernel/ipkernel.py", line 449, in do_execute
    res = shell.run_cell(
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/ipykernel/zmqshell.py", line 549, in run_cell
    return super().run_cell(*args, **kwargs)
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/IPython/core/interactiveshell.py", line 3075, in run_cell
    result = self._run_cell(
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/IPython/core/interactiveshell.py", line 3130, in _run_cell
    result = runner(coro)
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/IPython/core/async_helpers.py", line 128, in _pseudo_sync_runner
    coro.send(None)
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/IPython/core/interactiveshell.py", line 3334, in run_cell_async
    has_raised = await self.run_ast_nodes(code_ast.body, cell_name,
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/IPython/core/interactiveshell.py", line 3517, in run_ast_nodes
    if await self.run_code(code, result, async_=asy):
  File "/Users/drazenbaric/Library/Python/3.12/lib/python/site-packages/IPython/core/interactiveshell.py", line 3577, in run_code
    exec(code_obj, self.user_global_ns, self.user_ns)
  File "/var/folders/vl/_10dzjh5235cd5m8vvg55bqr0000gn/T/ipykernel_2179/2082852858.py", line 4, in <module>
    import tensorflow as tf
  File "/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/site-packages/tensorflow/__init__.py", line 468, in <module>
    importlib.import_module("keras.src.optimizers")
  File "/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/importlib/__init__.py", line 90, in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
  File "/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/site-packages/keras/__init__.py", line 7, in <module>
    from keras import _tf_keras as _tf_keras
  File "/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/site-packages/keras/_tf_keras/__init__.py", line 1, in <module>
    from keras._tf_keras import keras
  File "/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/site-packages/keras/_tf_keras/keras/__init__.py", line 7, in <module>
    from keras import activations as activations
  File "/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/site-packages/keras/activations/__init__.py", line 7, in <module>
    from keras.src.activations import deserialize as deserialize
  File "/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/site-packages/keras/src/__init__.py", line 13, in <module>
    from keras.src import visualization
  File "/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/site-packages/keras/src/visualization/__init__.py", line 1, in <module>
    from keras.src.visualization import draw_bounding_boxes
  File "/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/site-packages/keras/src/visualization/draw_bounding_boxes.py", line 11, in <module>
    import cv2
  File "/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/site-packages/cv2/__init__.py", line 181, in <module>
    bootstrap()
  File "/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/site-packages/cv2/__init__.py", line 153, in bootstrap
    native_module = importlib.import_module("cv2")
  File "/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/importlib/__init__.py", line 90, in import_module
    return _bootstrap._gcd_import(name[level:], package, level)

--- ERROR --- AttributeError: _ARRAY_API not found
```

Notes on this output: the cell failed at `import tensorflow as tf`. The import error comes from a NumPy 1.x / 2.x binary incompatibility in the `cv2` module that Keras imports. The NumPy and TensorFlow imports in this cell are the failing step. Later cells use `tf` and `np` without error, so the environment was apparently working when they ran.

## Cell 02 [markdown]

```markdown
## Zadatci
<br>

1. Promijenite način inicijalizacije težina tako da se za inicijalizaciju težina koriste navedene inicijalizacije:

   **(a)** jedinična normalna distribucija $X\sim \mathcal{N}(0,1)$

   **(b)** normalna distribucija $X\sim \mathcal{N}(0,\frac{1}{n_{in}})$ (**LeCun** normalna inicijalizacija).

   Nacrtajte graf koji će prikazivati kako se točnost mijenja za vrijeme treniranja; na istom grafu prikažite krivulje točnosti za He normalnu inicijalizaciju i inicijalizacije **a** i **b**.

<br>

2. „Na ruke” izračunajte predviđanja neuronske mreže trenirane koristeći biblioteku **Keras** za sve primjere iz skupa za testiranje. Izračunajte točnost klasifikacije i usporedite je s rezultatom dobivenim metodom `evaluate`.
```

Translation of the task (for reference): 1. Change the weight initialization so that the weights are initialized with (a) unit normal N(0,1) and (b) normal N(0, 1/n_in) (LeCun normal initialization). Plot how accuracy changes during training, with He normal, (a) and (b) curves on the same graph. 2. Compute by hand ("na ruke") the predictions of the Keras-trained network for all test examples. Compute the classification accuracy and compare it with the result of the `evaluate` method.

## Cell 03 [markdown]

```markdown
#### Priprema
> mreža "from scratch" i podaci
```

## Cell 04 [code]

```python
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_derivacija(z):
    return sigmoid(z) * (1 - sigmoid(z))

class CrossEntropyCost:
    @staticmethod
    def fn(a, y):
        return np.sum(np.nan_to_num(-y*np.log(a)-(1-y)*np.log(1-a)))

    @staticmethod
    def delta(z, a, y):
        return (a-y)

class Network:
    def __init__(self, sizes, init='he', cost=CrossEntropyCost):
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.cost = cost
        scale = {'he': lambda x: np.sqrt(2/x),
                 'normal': lambda x: 1.0,
                 'lecun': lambda x: np.sqrt(1/x)}[init]
        self.biases = [np.random.randn(y, 1) for y in sizes[1:]]
        self.weights = [np.random.randn(y, x) * scale(x)
                        for x, y in zip(sizes[:-1], sizes[1:])]

    def feedforward(self, a):
        for b, w in zip(self.biases, self.weights):
            a = sigmoid(np.dot(w, a) + b)
        return a

    def evaluate(self, data):
        results = [(np.argmax(self.feedforward(x)), np.argmax(y)) for (x, y) in data]
        return sum(int(x == y) for (x, y) in results)

    def fit(self, training_data, epochs, mini_batch_size, eta, test_data):
        n = len(training_data)
        history = []
        for epoch in range(epochs):
            random.shuffle(training_data)
            mini_batches = [training_data[k:k+mini_batch_size] for k in range(0, n, mini_batch_size)]
            for mini_batch in mini_batches:
                self.SGD_update(mini_batch, eta)
            acc = self.evaluate(test_data) / len(test_data)
            history.append(acc)
            print('epoha {0}: accuracy testiranje {1:.2f}%'.format(epoch + 1, 100.0 * acc))
        return history

    def SGD_update(self, mini_batch, eta):
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        for x, y in mini_batch:
            delta_nabla_b, delta_nabla_w = self.backprop(x, y)
            nabla_b = [nb + dnb for nb, dnb in zip(nabla_b, delta_nabla_b)]
            nabla_w = [nw + dnw for nw, dnw in zip(nabla_w, delta_nabla_w)]
        self.weights = [w - (eta / len(mini_batch)) * nw for w, nw in zip(self.weights, nabla_w)]
        self.biases = [b - (eta / len(mini_batch)) * nb for b, nb in zip(self.biases, nabla_b)]

    def backprop(self, x, y):
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        activation = x
        activations = [x]
        zs = []
        for b, w in zip(self.biases, self.weights):
            z = np.dot(w, activation) + b
            zs.append(z)
            activation = sigmoid(z)
            activations.append(activation)
        delta = self.cost.delta(zs[-1], activations[-1], y) * sigmoid_derivacija(zs[-1])
        nabla_b[-1] = delta
        nabla_w[-1] = np.dot(delta, activations[-2].transpose())
        for l in range(2, self.num_layers):
            z = zs[-l]
            sp = sigmoid_derivacija(z)
            delta = np.dot(self.weights[-l+1].transpose(), delta) * sp
            nabla_b[-l] = delta
            nabla_w[-l] = np.dot(delta, activations[-l-1].transpose())
        return (nabla_b, nabla_w)

def one_hot(labela):
    x = np.zeros((10, 1))
    x[labela] = 1.0
    return x
```

Output: none.

## Cell 05 [code]

```python
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0
```

Output: none.

## Cell 06 [code]

```python
train_data = [(np.reshape(x, (28*28, 1)), one_hot(y)) for x, y in zip(X_train, y_train)]
test_data = [(np.reshape(x, (28*28, 1)), one_hot(y)) for x, y in zip(X_test, y_test)]
```

Output: none.

## Cell 07 [code]

```python
epochs = 15
mini_batch_size = 64
learning_rate = 1.0
```

Output: none.

## Cell 08 [markdown]

```markdown
#### Rješenje 1.
> usporedba inicijalizacija težina
```

## Cell 09 [code]

```python
np.random.seed(7)
random.seed(7)
histories = {}
for init in ['he', 'normal', 'lecun']:
    print('\ninicijalizacija:', init)
    mreza = Network([784, 30, 10], init=init)
    histories[init] = mreza.fit(train_data, epochs, mini_batch_size, learning_rate, test_data)
```

Output (stdout, complete, per epoch test accuracy of the from-scratch 784-30-10 sigmoid network):

```
inicijalizacija: he
epoha 1: accuracy testiranje 90.63%
epoha 2: accuracy testiranje 92.03%
epoha 3: accuracy testiranje 93.05%
epoha 4: accuracy testiranje 93.51%
epoha 5: accuracy testiranje 93.68%
epoha 6: accuracy testiranje 94.07%
epoha 7: accuracy testiranje 94.31%
epoha 8: accuracy testiranje 94.49%
epoha 9: accuracy testiranje 94.73%
epoha 10: accuracy testiranje 94.81%
epoha 11: accuracy testiranje 94.86%
epoha 12: accuracy testiranje 95.19%
epoha 13: accuracy testiranje 95.16%
epoha 14: accuracy testiranje 95.25%
epoha 15: accuracy testiranje 95.20%

inicijalizacija: normal
epoha 1: accuracy testiranje 66.43%
epoha 2: accuracy testiranje 78.65%
epoha 3: accuracy testiranje 83.04%
epoha 4: accuracy testiranje 85.22%
epoha 5: accuracy testiranje 86.66%
epoha 6: accuracy testiranje 88.00%
epoha 7: accuracy testiranje 88.42%
epoha 8: accuracy testiranje 88.92%
epoha 9: accuracy testiranje 89.54%
epoha 10: accuracy testiranje 89.86%
epoha 11: accuracy testiranje 90.52%
epoha 12: accuracy testiranje 90.78%
epoha 13: accuracy testiranje 90.89%
epoha 14: accuracy testiranje 91.24%
epoha 15: accuracy testiranje 91.47%

inicijalizacija: lecun
epoha 1: accuracy testiranje 90.68%
epoha 2: accuracy testiranje 91.93%
epoha 3: accuracy testiranje 93.07%
epoha 4: accuracy testiranje 93.24%
epoha 5: accuracy testiranje 93.75%
epoha 6: accuracy testiranje 94.00%
epoha 7: accuracy testiranje 94.34%
epoha 8: accuracy testiranje 94.41%
epoha 9: accuracy testiranje 94.58%
epoha 10: accuracy testiranje 94.79%
epoha 11: accuracy testiranje 94.96%
epoha 12: accuracy testiranje 94.88%
epoha 13: accuracy testiranje 94.90%
epoha 14: accuracy testiranje 95.13%
epoha 15: accuracy testiranje 95.16%
```

## Cell 10 [code]

```python
labels = {'he': 'He normalna', 'normal': 'jedinična normalna (a)', 'lecun': 'LeCun normalna (b)'}
for init, h in histories.items():
    plt.plot(range(1, epochs + 1), h, marker='o', label=labels[init])
plt.xlabel('epoha')
plt.ylabel('točnost na skupu za testiranje')
plt.legend()
plt.grid(True)
plt.show()
```

Output: one image.

[Figure: line plot with markers, x-axis "epoha" (epochs 1 to 15), y-axis "točnost na skupu za testiranje" (test-set accuracy), range about 0.65 to 0.96, grid on. Three curves, legend lower right: "He normalna" (blue), "jedinična normalna (a)" (orange), "LeCun normalna (b)" (green). He and LeCun curves are almost identical: about 0.907 at epoch 1, about 0.93 at epoch 3, about 0.95 at epochs 12 to 15 (He peaks near 0.952, LeCun near 0.952 at the end). The unit normal (a) curve starts at about 0.665 at epoch 1, rises steeply to about 0.787 at epoch 2, and then climbs more slowly, reaching about 0.915 at epoch 15 and remaining clearly below the other two for all epochs.]

## Cell 11 [markdown]

```markdown
#### Rješenje 2.
> predviđanja Keras mreže "na ruke"
```

## Cell 12 [code]

```python
tf.keras.utils.set_random_seed(7)
model = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(30, activation='sigmoid',
                          kernel_initializer=tf.keras.initializers.HeNormal(seed=7),
                          bias_initializer=tf.keras.initializers.RandomNormal(mean=0.0, stddev=1.0, seed=7)),
    tf.keras.layers.Dense(10, activation='sigmoid',
                          kernel_initializer=tf.keras.initializers.HeNormal(seed=7),
                          bias_initializer=tf.keras.initializers.RandomNormal(mean=0.0, stddev=1.0, seed=7))
])
model.compile(loss='categorical_crossentropy',
              optimizer=tf.keras.optimizers.SGD(learning_rate=learning_rate),
              metrics=['accuracy'])
```

Output: none.

## Cell 13 [code]

```python
y_train_oh = tf.keras.utils.to_categorical(y_train)
y_test_oh = tf.keras.utils.to_categorical(y_test)
model.fit(X_train, y_train_oh, epochs=epochs, batch_size=mini_batch_size, validation_data=(X_test, y_test_oh))
```

Output: Keras training log for 15 epochs, 938 steps per epoch. Each epoch prints an `Epoch N/15` header followed by per-batch progress-bar lines; the per-batch lines are omitted here. The final progress line of each epoch (ANSI colour codes removed; training metrics are running averages over the epoch) is:

```
Epoch 1/15
938/938 ━━━━━━━━━━━━━━━━━━━━ 1s 482us/step - accuracy: 0.8976 - loss: 0.3551 - val_accuracy: 0.9395 - val_loss: 0.2057
Epoch 2/15
938/938 ━━━━━━━━━━━━━━━━━━━━ 0s 417us/step - accuracy: 0.9445 - loss: 0.1921 - val_accuracy: 0.9518 - val_loss: 0.1628
Epoch 3/15
938/938 ━━━━━━━━━━━━━━━━━━━━ 0s 410us/step - accuracy: 0.9543 - loss: 0.1550 - val_accuracy: 0.9576 - val_loss: 0.1454
Epoch 4/15
938/938 ━━━━━━━━━━━━━━━━━━━━ 0s 413us/step - accuracy: 0.9612 - loss: 0.1330 - val_accuracy: 0.9597 - val_loss: 0.1355
Epoch 5/15
938/938 ━━━━━━━━━━━━━━━━━━━━ 0s 502us/step - accuracy: 0.9658 - loss: 0.1176 - val_accuracy: 0.9598 - val_loss: 0.1298
Epoch 6/15
938/938 ━━━━━━━━━━━━━━━━━━━━ 0s 421us/step - accuracy: 0.9691 - loss: 0.1062 - val_accuracy: 0.9614 - val_loss: 0.1253
Epoch 7/15
938/938 ━━━━━━━━━━━━━━━━━━━━ 0s 434us/step - accuracy: 0.9717 - loss: 0.0974 - val_accuracy: 0.9641 - val_loss: 0.1221
Epoch 8/15
938/938 ━━━━━━━━━━━━━━━━━━━━ 0s 408us/step - accuracy: 0.9737 - loss: 0.0902 - val_accuracy: 0.9652 - val_loss: 0.1201
Epoch 9/15
938/938 ━━━━━━━━━━━━━━━━━━━━ 0s 438us/step - accuracy: 0.9753 - loss: 0.0840 - val_accuracy: 0.9660 - val_loss: 0.1189
Epoch 10/15
938/938 ━━━━━━━━━━━━━━━━━━━━ 0s 411us/step - accuracy: 0.9771 - loss: 0.0788 - val_accuracy: 0.9659 - val_loss: 0.1185
Epoch 11/15
938/938 ━━━━━━━━━━━━━━━━━━━━ 0s 404us/step - accuracy: 0.9787 - loss: 0.0741 - val_accuracy: 0.9660 - val_loss: 0.1184
Epoch 12/15
938/938 ━━━━━━━━━━━━━━━━━━━━ 0s 413us/step - accuracy: 0.9800 - loss: 0.0699 - val_accuracy: 0.9654 - val_loss: 0.1188
Epoch 13/15
938/938 ━━━━━━━━━━━━━━━━━━━━ 0s 412us/step - accuracy: 0.9812 - loss: 0.0661 - val_accuracy: 0.9656 - val_loss: 0.1194
Epoch 14/15
938/938 ━━━━━━━━━━━━━━━━━━━━ 0s 432us/step - accuracy: 0.9826 - loss: 0.0627 - val_accuracy: 0.9655 - val_loss: 0.1203
Epoch 15/15
938/938 ━━━━━━━━━━━━━━━━━━━━ 0s 443us/step - accuracy: 0.9837 - loss: 0.0596 - val_accuracy: 0.9647 - val_loss: 0.1212
```

The same epoch-end values as a table:

| Epoch | accuracy (train) | loss (train) | val_accuracy | val_loss |
|---|---|---|---|---|
| 1 | 0.8976 | 0.3551 | 0.9395 | 0.2057 |
| 2 | 0.9445 | 0.1921 | 0.9518 | 0.1628 |
| 3 | 0.9543 | 0.1550 | 0.9576 | 0.1454 |
| 4 | 0.9612 | 0.1330 | 0.9597 | 0.1355 |
| 5 | 0.9658 | 0.1176 | 0.9598 | 0.1298 |
| 6 | 0.9691 | 0.1062 | 0.9614 | 0.1253 |
| 7 | 0.9717 | 0.0974 | 0.9641 | 0.1221 |
| 8 | 0.9737 | 0.0902 | 0.9652 | 0.1201 |
| 9 | 0.9753 | 0.0840 | 0.9660 | 0.1189 |
| 10 | 0.9771 | 0.0788 | 0.9659 | 0.1185 |
| 11 | 0.9787 | 0.0741 | 0.9660 | 0.1184 |
| 12 | 0.9800 | 0.0699 | 0.9654 | 0.1188 |
| 13 | 0.9812 | 0.0661 | 0.9656 | 0.1194 |
| 14 | 0.9826 | 0.0627 | 0.9655 | 0.1203 |
| 15 | 0.9837 | 0.0596 | 0.9647 | 0.1212 |

Final call output: `<keras.src.callbacks.history.History at 0x337fcc860>`

Note: the first epoch's `accuracy` / `loss` on the first batches were 0.0625 / 2.8553, so the epoch-1 averages are dominated by the early high-loss batches.

## Cell 14 [code]

```python
_, keras_acc = model.evaluate(X_test, y_test_oh, verbose=0)
print('evaluate: {:.2f}%'.format(100.0 * keras_acc))
```

Output (stdout):

```
evaluate: 96.47%
```

## Cell 15 [code]

```python
W1, b1, W2, b2 = model.get_weights()
A = X_test.reshape(len(X_test), -1)
A = sigmoid(A @ W1 + b1)
A = sigmoid(A @ W2 + b2)
manual_acc = np.mean(A.argmax(axis=1) == y_test)
print('na ruke: {:.2f}%'.format(100.0 * manual_acc))
print('razlika: {:.2e}'.format(abs(manual_acc - keras_acc)))
```

Output (stdout):

```
na ruke: 96.47%
razlika: 1.64e-08
```

## Key takeaways

**Task (Croatian, as written in the notebook)**
- Task 1: change the weight initialization to (a) N(0,1) and (b) N(0, 1/n_in) (LeCun), and plot test accuracy during training against He normal initialization on one graph.
- Task 2: compute the Keras network's predictions "by hand" (`na ruke`) on all test examples, compute classification accuracy, and compare with `model.evaluate`.

**Implementation (from-scratch network, cell 04)**
- Architecture `[784, 30, 10]`, sigmoid activations on both layers, biases initialized N(0,1) (`np.random.randn`).
- Weight scale per init: `he` uses sqrt(2/n_in), `lecun` uses sqrt(1/n_in), `normal` uses 1.0. The `lecun` option matches task (b) and `normal` matches task (a).
- Cost: cross-entropy, with `delta = a - y` at the output (sigmoid + cross-entropy). The backprop routine follows the standard layer-by-layer delta recursion (inference from the code; the notebook does not name a source).
- Hyperparameters: 15 epochs, mini-batch size 64, learning rate (eta) 1.0, SGD with the update divided by batch size. Seeds: `np.random.seed(7)` and `random.seed(7)`.
- Input preprocessing: pixels scaled to [0, 1] and flattened to 784x1 column vectors; labels one-hot encoded to 10x1 vectors.

**Results (from-scratch network, cell 09, test accuracy)**
- He normal: 90.63% after epoch 1, 95.20% at epoch 15 (peak 95.25% at epoch 14).
- LeCun normal (b): 90.68% after epoch 1, 95.16% at epoch 15 (peak 95.16% at epoch 15).
- Unit normal (a): 66.43% after epoch 1, 91.47% at epoch 15. This initialization learns much more slowly and ends about 4 points below He and LeCun.
- Interpretation from the graph: He and LeCun behave almost identically in the outputs. Their weight variances differ by a factor of two (He is 2/n, LeCun is 1/n; standard deviations sqrt(2/n) vs sqrt(1/n)), and the notebook states no reason for the near-identical curves. The unit normal init gives weights of std 1 with 784 inputs, so pre-activations are large; the sigmoid saturation that would explain the slow start is an inference and is not shown in any output.

**Keras network (cells 12 to 14)**
- Same architecture 784 to 30 to 10 with sigmoid layers, He normal kernel initialization (seed 7), bias RandomNormal(0, 1) (seed 7), SGD with learning rate 1.0, batch 64, 15 epochs, categorical cross-entropy.
- Keras reaches train accuracy 0.9837 and loss 0.0596 at epoch 15. Validation accuracy peaks around epochs 9 to 11 at about 0.966 (val_loss minimum 0.1184 at epoch 11), then drifts slightly down to 0.9647 at epoch 15.
- `model.evaluate` on the test set gives 96.47%.

**Manual prediction check (cell 15)**
- The manual forward pass uses the Keras weights `W1, b1, W2, b2` with the same sigmoid computation, and gives 96.47% accuracy.
- The difference from `evaluate` is 1.64e-08, which is float32 rounding and confirms the two computations agree.

**Student's answers vs. the task**
- Task 1: the student implemented both requested initializations as options (`'normal'` = (a), `'lecun'` = (b)), trained with He for comparison, and plotted all three curves on one graph, with accuracy against epoch (the task text does not specify the axes). Labels are in Croatian and match the task wording.
- Task 2: the student computed predictions manually from the Keras weights and compared the accuracy with `evaluate`, as requested. The two values match to two decimals (96.47%).
- The student left no prose conclusions or written commentary in the notebook. The markdown cells only contain the section headings ("Rješenje 1.", "Rješenje 2.") and short subtitles. The interpretation above is from the outputs, not from the student's text.
- Cell 01 (imports) failed in the run shown, with a NumPy 1.x / 2.x incompatibility traceback from `cv2` via Keras. This is an environment problem, not part of the task, and the later cells ran.
