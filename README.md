# Eksperyment Deep Learning: Klasyfikacja Obrazów (MLP vs CNN)

Projekt badawczo-wdrożeniowy skupiający się na porównaniu dwóch fundamentalnych architektur sieci neuronowych – **Wielowarstwowego Perceptronu (MLP)** oraz **Splotowej Sieci Neuronowej (CNN)** – w zadaniu klasyfikacji wieloklasowej obrazów. Eksperyment został przeprowadzony na popularnym benchmarku **Fashion MNIST**.

Głównym wyróżnikiem tego projektu jest głęboka analiza inżynieryjna przepływu danych przez warstwy sieci, optymalizacja pamięciowa oraz szczegółowa interpretacja błędów modelu na podstawie macierzy pomyłek (Confusion Matrix).

---

## 🎯 Cel Eksperymentu
Celem projektu było zbudowanie modelu sztucznej inteligencji zdolnego do precyzyjnego rozpoznawania 10 kategorii ubrań (od T-shirtów po buty za kostkę) na podstawie czarno-białych zdjęć o niskiej rozdzielczości (28x28 pikseli). Projekt demonstruje przewagę warstw splotowych nad klasycznymi warstwami gęstymi w zadaniach przetwarzania obrazu (Computer Vision).

## 🛠️ Technologie i Biblioteki
* **Python** (środowisko Jupyter Notebook)
* **TensorFlow / Keras** (budowa i trenowanie sieci neuronowych)
* **NumPy** (manipulacje na macierzach wielowymiarowych N-Dimensional Arrays)
* **Matplotlib & Seaborn** (wizualizacja danych, krzywych uczenia oraz macierzy pomyłek)
* **Scikit-Learn** (ewaluacja modeli)

---

## 📊 Przepływ Projektu i Metodologia

### 1. Eksploracyjna Analiza Danych (EDA)
Zbiór Fashion MNIST zawiera 60 000 obrazów treningowych i 10 000 obrazów testowych. W projekcie zaprezentowano, jak komputer "widzi" obraz za pomocą dwuwymiarowej macierzy liczb `numpy.ndarray` (wartości od 0 do 255 reprezentujące skalę szarości), co pozwala zrozumieć matematyczną naturę krawędzi i kształtów w wizji komputerowej.

### 2. Inżynieria Cech (Feature Engineering)
Przed podaniem danych do sieci wykonano kluczowe operacje:
* **Normalizacja:** Spłaszczono przestrzeń wartości pikseli dzieląc je przez `255.0` (skalowanie do przedziału [0, 1]), co zapobiega matematycznej niestabilności (eksplodującym gradientom) i przyspiesza konwergencję.
* **Reshaping:** Dodano dodatkowy wymiar reprezentujący kanał koloru (`[szerokość, wysokość, kanały]`), wymagany przez warstwy splotowe Keras.

---

## 🏗️ Architektury Modelu

### Model A: Klasyczna Sieć Gęsta (MLP)
Sieć spłaszcza obrazek do długiego wektora (28x28 = 784 cechy) i szuka zależności w ciągu jednowymiarowym.
* `Flatten` -> `Dense (128, ReLU)` -> `Dropout (0.2)` -> `Dense (10, Softmax)`

### Model B: Sieć Splotowa (CNN) – *Zwycięzca*
Sieć skanuje obraz dwuwymiarowymi filtrami, wyłapując krawędzie, tekstury, a następnie całe obiekty bez utraty informacji przestrzennej.
* `Conv2D (32, 3x3, ReLU)` -> `MaxPooling2D (2x2)` -> `Conv2D (64, 3x3, ReLU)` -> `MaxPooling2D (2x2)` -> `Flatten` -> `Dense (64, ReLU)` -> `Dense (10, Softmax)`

**Podsumowanie parametrów sieci CNN (`model.summary()`):**
* **Total params:** 121,930 (~476 KB)
* Warstwy splotowe wykazują się ogromną oszczędnością pamięciową (generują zaledwie ułamek wag w porównaniu do warstw gęstych, wykonując przy tym najbardziej kluczową pracę ekstrakcji cech).

---

## 📈 Wyniki i Ewaluacja

Po przeprowadzeniu 10 epok treningu z rozmiarem wsadu (batch size) równym 64, modele osiągnęły następującą skuteczność (Accuracy) na odłożonym zbiorze testowym:

| Architektura Modelu | Skuteczność (Test Accuracy) | Loss (Funkcja Straty) |
| :--- | :---: | :---: |
| **Multi-Layer Perceptron (MLP)** | **87.83%** | 0.3179 |
| **Convolutional Neural Network (CNN)** | **91.07%** | 0.2522 |

### Krzywa Uczenia
Wykres walidacyjny jednoznacznie udowodnił wyższość CNN od pierwszej epoki. Model splotowy charakteryzuje się znacznie wyższą dynamiką uczenia (szybka zbieżność) i stabilnością.

### Wnioski z Macierzy Pomyłek (Confusion Matrix)
Głęboka analiza błędów sieci CNN ujawniła fascynujące zjawiska:
1. **Idealne Geometrie:** Model bezbłędnie rozpoznaje *Tenisówki*, *Torebki* oraz *Spodnie* (skuteczność bliska 100%). Ich unikalne kształty geometryczne są łatwe do wyizolowania przez filtry splotowe.
2. **Pięta Achillesa (Kategoria "Koszula"):** Koszule były najczęściej myloną kategorią (często klasyfikowane jako T-shirty lub Płaszcze). W rozdzielczości 28x28 detale takie jak kołnierzyk czy guziki zlewają się w pojedyncze piksele, co utrudnia sieci ekstrakcję unikalnych cech.
3. **Rekomendacje Optymalizacyjne:** Aby rozwiązać ten problem w przyszłości, warto wdrożyć technikę **Data Augmentation** (augmentację danych) skupioną na rotacji i skalowaniu trudnych klas lub zwiększyć rozdzielczość wejściową obrazów do 64x64.

---

## 🚀 Jak uruchomić projekt lokalnie

1. Sklonuj to repozytorium:
   ```bash
   git clone [https://github.com/K-Grunke/MLP-vs-CNN-fashion.git](https://github.com/K-Grunke/MLP-vs-CNN-fashion.git)
   cd MLP-vs-CNN-fashion
2. Zainstaluj wymagane biblioteki:
    ```bash
    pip install tensorflow numpy matplotlib seaborn scikit-learn jupyter
3. Uruchom Jupyter Notebook:
    ```bash
    jupyter notebook
4. Przejdź do folderu o nazwie notebook, otwórz plik MLP-vs-CNN-fashion.ipynb i uruchom wszystkie komórki.