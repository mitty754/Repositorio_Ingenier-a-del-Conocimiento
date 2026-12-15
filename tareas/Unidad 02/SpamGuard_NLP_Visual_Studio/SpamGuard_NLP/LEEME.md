# SpamGuard NLP | Ingeniería del Conocimiento (UNCP)

## Inicio en Windows / Visual Studio Code
1. Extraer el ZIP completo (no ejecutar dentro del ZIP).
2. Tener Python 3.10, 3.11 o 3.12 instalado; se recomienda Python 3.12 de https://www.python.org/downloads/ y marcar Add Python to PATH.
3. Abrir `SpamGuard.code-workspace` en VS Code, o Archivo > Abrir carpeta y seleccionar SpamGuard_NLP. En Visual Studio 2022 con soporte Python, también se puede abrir la carpeta y usar el mismo iniciador.
4. Doble clic en `INICIAR.bat` desde el Explorador, o ejecutar `./INICIAR.bat` desde la terminal integrada. Se crea un entorno virtual, se instalan las dependencias y se descargan los datos y GloVe. Se abre el navegador en http://127.0.0.1:8765. Dejar abierta la consola mientras se usa la aplicación.
5. Para cerrar, Ctrl+C en la consola. Para volver a iniciar, ejecutar el mismo archivo. No es necesario copiar código.

La primera ejecución requiere internet (GloVe: ~128 MiB comprimidos, además de dependencias). Después se reutilizan los archivos locales; la aplicación analiza sin enviar el mensaje a terceros. Si se bloquea la descarga por proxy/firewall, revisar la conexión. Si se necesita reentrenar: `INICIAR.bat --retrain`. Si el puerto está ocupado: `INICIAR.bat --port 8766`. Para depurar en VS Code, instalar la extensión Python y seleccionar `.venv/Scripts/python.exe`, después F5.

## Demostración
Usar los botones de ejemplos, analizar un mensaje y observar etiqueta, probabilidades, cobertura y vector. Ir a Evaluación del modelo para mostrar las métricas calculadas con la partición de prueba y las matrices de confusión. La aplicación está en español; los mensajes deben estar en inglés.

## Método
Adaptación de Semana_13_Vectorizacion_texto.ipynb, Parte 3, celdas 28, 32 y 33 (índices desde cero): GloVe 100d, promedio de embeddings y regresión logística frente a TF-IDF. Se conserva GloVe fijo, se entrena un clasificador para una tarea distinta (Transfer Learning mediante extracción de características). Se eliminan duplicados normalizados y conflictos, se usa 75/25 estratificado con semilla 42 y se ajusta TF-IDF solo con entrenamiento. Ambos clasificadores usan ponderación de clases para atender el desbalance. No se inventan métricas. No se garantiza que GloVe supere a TF-IDF.

## Archivos
- `motor.py`: descarga, tokenización, vectorización, entrenamiento, evaluación, predicción.
- `app.py`: servidor HTTP local y API.
- `web/`: interfaz HTML, CSS y JavaScript.
- `data/`: dataset descargado en primera ejecución.
- `modelos/`: embeddings y clasificadores generados localmente.
- `INICIAR.bat`: instalación y arranque automáticos.
- `requirements.txt`: dependencias.

## Referencias
- UCI Machine Learning Repository. SMS Spam Collection: https://archive.ics.uci.edu/dataset/228/sms+spam+collection (DOI 10.24432/C5CC84).
- Pennington, Socher y Manning (2014). GloVe: Global Vectors for Word Representation. https://nlp.stanford.edu/projects/glove/
- Gensim Data: https://github.com/piskvorky/gensim-data
- Notebook del curso: Semana_13_Vectorizacion_texto.ipynb, Parte 3.

Limitación: el promedio de embeddings no conserva el orden, los textos en español no están validados y una etiqueta HAM no asegura que un mensaje sea seguro. Este proyecto es una demostración académica, no un filtro de producción.
