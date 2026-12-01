# Proyecto-Final-DDR-RRT
## Ejecucion
### Windows
Para poder ejecutar este proyecto en Windows se deberá contar con algún subsistema de Linux, se recomienda WSL que ya viene incluido con Windows 11 y se deben seguir los mismo pasos que para MacOS y Linux
### MacOS y Linux
Se debe crear un ambiente virtual usando Python3.12, esto con ``pyenv-virtualenv``, en este se deben instalar las siguientes librerias usando PyPI
-  Matplotlib
-  Numpy
-  OMPL (no confundir con PyOMPL)
Esto se puede hacer con el siguiente comando

``pip install matplotlib numpy ompl``
Una vez que se creo el ambiente y se instalaron las dependencias se debe activar el ambiente y se puede ejecutar sin problemas.
## Instrucciones
### Modos de ejecucion
El programa tiene diferentes modos de ejecución según los argumentos que se le pasen
- --integradores: Muestra comparativas entre el método de Euler y Runge-Kutta
- --ompl: Realiza múltiples ejecuciones y calcular ciertas estadísticas para compara los integradores
- - --paso: Define el tamaño de paso para las ejecuciones (0.5 por defecto)
  - --n: Define la cantidad de experimentos (10 por defecto)
- --tiempo x: Modifica el tiempo máximo de planeación del RRT (10s por defecto)
Solo se puede especificar uno de los parámetros principales anteriores.
### Interacción con el simulador
Los controles del simulador son:
- Click izquierdo/derecho: El primer click indica el estado inicial/meta y el segundo click indica la orientación del estado inicial/meta
- R: Reinicia el simulador
- Enter: Inicia la planeación, si se encuentra un plan que llega a la meta se muestra la expansión del RRT, sino se indica que se debe replanear, esto se hace igual con Enter o se pueden mover de posición los estados para reiniciar.
- S: Guarda una captura de ese momento de la simulación
- G: Guarda la animación completa, se demora ~2 minutos.
Cuando si se encuentra un camino con el planificador se muestra la cantidad de controles y la duración del camino, la duración real no se refleja en la animación que se guarda ya que esta esta acelerada.
## Resultados
Ejemplo sencillo

<img width="480" height="480" alt="simulacion_20261201_171411" src="https://github.com/user-attachments/assets/c14964eb-fdd9-44c6-a26e-86fc10db29d1" />

Ejemplo de los estados de prueba

<img width="480" height="480" alt="simulacion_20261201_165931" src="https://github.com/user-attachments/assets/b67c81a8-71cc-4aa5-917d-6c44b33bb6c2" />


Ejemplo de un caso un poco más complicado

<img width="480" height="480" alt="simulacion_20261201_153113" src="https://github.com/user-attachments/assets/6abe437f-d0f4-4395-a8e5-f9d9f879f3a0" />



