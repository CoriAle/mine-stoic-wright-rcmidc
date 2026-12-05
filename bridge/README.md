# so101_bridge — SO-101 → Stretch 4 (PhyRC 2027) y → AgileX NERO (MuJoCo)

Puente de teleoperación con el SO-101 y base TP-GMM para aprender movimientos de cuerpo completo (base móvil + brazo). Todo está en numpy y se puede probar sin Isaac.

```
so101_bridge/            núcleo (sin Isaac, sin ROS)
  urdf_chain.py          FK/Jacobiano leídos del URDF
  so101.py               cinemática del SO-101: leader (handle) y follower usado como leader (gripper_frame)
  stretch4.py            FK + IK de cuerpo completo en forma cerrada del Stretch 4 (constantes del USD del reto)
  clutch.py              mapeo relativo con clutch (posición escalada + rotación en marco base)
  tracking.py            ley de seguimiento común: configuración deseada → acción (2,9)
  stretch_teleop.py      SO-101 → un Stretch (IK cuerpo completo, base, agarre con "armado")
  phyrc_hook.py          inyección en el grabador oficial del reto, sin editar su código (teclas B, N, M)
  body.py                modelo del cuerpo: keypoints → cápsulas; plantilla del maniquí; keypoints 2D → 3D
  base_placement.py      pose óptima de la base para una trayectoria de agarre cerca de la persona
  nero_mujoco.py         SO-101 → NERO: IK DLS 7-DoF sobre su MJCF
  nero_real.py           SO-101 → NERO real por CAN (pyAgxArm): protecciones, registro, multiseno
  mujoco_scene.py        MJCF de la escena del reto (dos Stretch 4, mesas, banco, maniquí, camisa, 5 cámaras)
  mujoco_phyrc.py        gemelo cinemático: misma acción (2,9), mismas observaciones, mismo Bridge
  protocol.py            UDP host↔contenedor (100 Hz, varios brazos, eventos de re-sync)
scripts/
  so101_stream.py        corre en el HOST con LeRobot: lee el brazo y transmite
  phyrc_so101.sh         lanza ./run.sh gui con el puente activo
  nero_mujoco_teleop.py  visor MuJoCo del NERO controlado por el SO-101
  nero_real_teleop.py    NERO real controlado por el SO-101; --check-fk, --excite, --dry-run
  nero_log_summary.py    del registro: envolvente de tiempos y ARX con retardo por articulación
  extract_stretch4_kinematics.py   regenera data/stretch4_kinematics.json desde el USD
  inspect_frames.py      verifica/calibra los marcos de tarea en sus grabaciones
  annotate_body.py       mide los keypoints del maniquí una vez (MediaPipe o clics) → body_template.json
  make_submission.py     checkpoint TP-GMM → submission.zip
  build_mujoco_assets.py extrae el Stretch 4 del USD del reto (árbol cinemático + mallas locales)
  phyrc_mujoco.py        gemelo MuJoCo: teleop con SO-101, correr una política o reproducir un policy.hdf5
docker/                  imagen que EXTIENDE phyrc-2027:isaac-6.0.1 (solo para grabar demos)
tpgmm/                   TP-GMM por fases + percepción de marcos + política (2,9)
tests/                   33 pruebas (ver "Qué está verificado"); 7 se omiten sin el repositorio del reto, h5py u OpenGL
```

## Cinemática (de dónde sale cada número)

- **Stretch 4**: se extrajo de `assets/custom/robots/stretch_4/stretch_4.usd` del repositorio del reto. En el Stretch 4 el brazo telescópico extiende hacia **+X de la base** (no hacia un costado como en el Stretch 2/3), y la base es holonómica. Por eso la IK es cerrada: z → lift, x → brazo (el exceso pasa a la base), y → desplazamiento lateral de la base, y la orientación → muñeca yaw-pitch-roll (Z-Y-X). Contra el `grasp_pose_base` que PhysX registró en el ejemplo oficial (2,284 muestras), el error máximo es de 1.7 µm y 6e-5°.
- **SO-101**: viene de `so101_leader_new_calib.urdf` (TheRobotStudio). El cero es la convención "new calib" de LeRobot (`use_degrees=True`), que es la misma que LeRobot pasa a ese URDF. Si usan el follower como entrada, se toma `so101_new_calib.urdf` con herramienta `gripper_frame_link`.
- **NERO**: la IK corre sobre **su propio MJCF**. Sin modelo, se arma uno cinemático desde `nero_description.urdf` (piper_ros, rama humble_beta1). En ese modelo, la FK de MuJoCo coincide con la del URDF a 2e-15.

## Competencia: grabar demostraciones

```bash
# 1) imagen extendida (una vez; solo agrega archivos a la oficial)
docker build -f docker/Dockerfile -t phyrc-so101 .

# 2a) un solo leader: B lo pasa al otro robot y el leader se re-sincroniza solo (motorizado)
scripts/phyrc_so101.sh ~/PhyRC_2027_Challenge single --evaluate 1
python scripts/so101_stream.py --kind leader --port /dev/ttyACM0 --id my_leader --resync

# 2b) dos SO-101 (bimanual): leader → robot_0, follower con torque apagado → robot_1;
#     B los intercambia y AMBOS se re-sincronizan a la postura que tenía cada robot
scripts/phyrc_so101.sh ~/PhyRC_2027_Challenge dual --evaluate 1
python scripts/so101_stream.py --kind leader   --port /dev/ttyACM0 --id my_leader   --arm 0 --resync
python scripts/so101_stream.py --kind follower --port /dev/ttyACM1 --id my_follower --arm 1 --resync
```

Teclas dentro de la ventana de Isaac:

- **B**: en single, pasa el leader al otro robot; en dual, intercambia los dos brazos entre los robots.
- **N** abre o cierra el clutch: los robots se quedan quietos y puedes reacomodar los SO-101.
- **M** alinea la base con la persona (ver la sección siguiente). Necesita `--training-render live`.
- Las teclas originales siguen funcionando y tienen prioridad sobre el SO-101 en el robot que tocan. Cuando las sueltas, el brazo se vuelve a enganchar sin brincos.

Para practicar sin generar dataset: `STRETCH4_SO101_PRACTICE=1 scripts/phyrc_so101.sh ...`.

Cómo funciona por dentro:

- El mapeo es relativo con clutch. Al cambiar de robot, el que sueltas no se mueve y el nuevo se engancha sin saltar.
- **Re-sync motorizado (single y dual):** el simulador guarda, por robot, la postura articular del brazo que lo manejaba. Cuando un brazo recibe un robot que ya había manejado, el simulador le envía esa postura a su streamer (UDP 50102 + id del brazo). El streamer enciende el torque, lo lleva ahí con perfil de jerk mínimo (~0.8 s), lo suelta y confirma. Hasta recibir la confirmación (o 3 s), el robot no sigue al brazo, así que el movimiento de re-sync nunca llega al robot. La postura viaja en radianes URDF, así que se puede pasar del leader al follower.
- El agarre solo se "arma" cuando el gatillo coincide con el estado actual de la pinza. Así, al cambiar a un robot que tiene la camisa agarrada, no la suelta.
- Se ajusta con estas variables: `STRETCH4_SO101_SCALE="1.5,1.5,2.0"` (x brazo/base, y base lateral, z lift), `STRETCH4_SO101_USE_BASE=0` (sin base), `STRETCH4_SO101_KP`, `STRETCH4_SO101_LEADER_YAW_DEG`, `STRETCH4_SO101_RESYNC=0` (desactiva el re-sync).

## Alinear el workspace con la persona (pose óptima de la base)

En el Stretch 4 el brazo extiende sobre +X de la base y el lift sobre +Z, así que cualquier trayectoria de agarre cuya coordenada lateral sea constante en el marco de la base se ejecuta **sin mover la base**: solo brazo y lift. `base_placement.optimize` busca el heading (1-D, cada 4°, con unas pocas inclinaciones de muñeca). Para cada heading, la mejor posición sale en forma cerrada: lateral medio en el plano del brazo y carrera del brazo centrada. Después un pattern search refina (x, y, θ) sobre el costo completo:

| término | qué penaliza |
|---|---|
| lateral | desplazamiento lateral que todavía haría falta durante la trayectoria |
| travel | avance recto de la base cuando la trayectoria es más larga que la carrera del brazo (0.52 m) |
| limits / centre | lift fuera de límites; brazo y lift lejos del centro de su rango |
| body | holgura < 6 cm entre las cápsulas del robot (base, mástil, cabeza, brazo telescópico en cada muestra) y las del cuerpo |
| robots | menos de ~0.68 m entre centros de las bases |
| prior | alejarse de la pose actual o de la demostrada |

Con la plantilla del maniquí, para las mangas sale lo que uno esperaría: el robot de frente al brazo de la persona, con su eje de extensión alineado al brazo humano (menos de 15°), cero desplazamiento lateral durante el jalón, unos 16 cm de avance recto porque mano→hombro es más largo que la carrera, la muñeca inclinada para que el brazo telescópico pase por encima, y 14 cm de holgura. `optimize_pair` coloca los dos robots alternando, cada uno con el otro como obstáculo.

El cuerpo viene de `body.BodyModel`:

- **Fase 1 (PhyRC):** el maniquí es rígido. Se mide una vez con `scripts/annotate_body.py` sobre una grabación `--no-randomization` (MediaPipe o clics sobre la imagen overview, levantados con la profundidad) y en cada episodio se mueve con el marco estimado del maniquí. La plantilla por defecto es una aproximación antropométrica.
- **Fase 2 (persona real):** `lift_keypoints` levanta los keypoints de cualquier estimador 2D con la profundidad de una cámara RGB-D.

Dónde se usa:

- **Teleop, tecla M:** elige la subtarea más cercana a la pinza activa (manga izquierda o derecha, cabeza, torso), optimiza y lleva la base a esa pose mientras la IK mantiene la pinza. La x, la z y la orientación se mantienen exactas; un movimiento lateral de la base se ve como deriva de la pinza hasta llegar. Conviene usarla antes de agarrar o para correcciones pequeñas. Archivos opcionales en `output/`: `STRETCH4_SO101_FRAMES_CAL=/output/frames_calibration.json` y `STRETCH4_SO101_BODY_TEMPLATE=/output/body_template.json`.
- **Política TP-GMM, `base_mode='optimized'`** (lo que usa `make_submission.py` por defecto): al entrar a cada fase toma la trayectoria de agarre que da el GMR para los dos robots, coloca ambas bases con `optimize_pair` (usando como prior la base demostrada) y deja que brazo, lift y muñeca sigan la trayectoria desde ahí. La primera llamada de cada fase tarda ~0.5–0.8 s de CPU.

**Qué se graba:** la acción normalizada (2,9), que pasa por `decode_action` y el controlador oficial, igual que con el teclado, solo que ahora con valores continuos. El hook no toca la física, la escena ni el evaluador. La imagen `phyrc-so101` es solo para recolectar demostraciones; para evaluar y enviar se usa la imagen oficial. Conviene confirmarlo en el foro de Codabench, porque el reto pide documentar cómo se generaron los datos.

## NERO en MuJoCo

```bash
python scripts/so101_stream.py --kind leader --port /dev/ttyACM0 --id my_leader
python scripts/nero_mujoco_teleop.py --model ~/su_escena_nero.xml --ee-site <site_del_efector> \
       [--gripper-actuator <nombre>] [--scale 1.5] [--leader-yaw-deg 0]
```

Si el modelo tiene actuadores de posición en joint1..7, la simulación corre con física; si no, el script pone las posiciones de las juntas directamente (modo cinemático). La tecla N es el clutch. El mismo `so101_stream.py` sirve para la competencia y para el NERO.

## NERO real (CAN, pyAgxArm)

Mismo mapeo que en MuJoCo (clutch + IK DLS sobre el modelo del NERO), pero los objetivos articulares van al brazo
real con `pyAgxArm` (`so101_bridge/nero_real.py`, `scripts/nero_real_teleop.py`). Cada ciclo (50 Hz por defecto):
lee las articulaciones medidas, calcula el objetivo, aplica las protecciones y escribe con `move_j` (modo
posición-velocidad, suavizado por el controlador). `--mode js` (`move_js`, sin suavizado) exige `--allow-js`:
AgileX lo clasifica como de muy alto riesgo.

```bash
pip install pyAgxArm            # o desde github.com/agilexrobotics/pyAgxArm
# 1) una vez: ¿el modelo y el brazo coinciden en ceros, signos y orden de articulaciones? (no mueve nada)
python scripts/nero_real_teleop.py --check-fk --channel can0 --firmware V120
# 2) teleoperación (en otra terminal, so101_stream.py como siempre)
python scripts/nero_real_teleop.py --channel can0 --firmware V120 --model ~/nero/scene.xml --ee-site tcp --log demo.npz
# 3) identificación (experimento X2, ver LSDC-FISICC/SO101-ARM-Papers, privado): multiseno en una articulación, sin líder
python scripts/nero_real_teleop.py --channel can0 --firmware V120 --excite 2 --amp-deg 3 --band-hz 0.1 2 \
       --duration 30 --rate 50 --log nero_j2.npz
python scripts/nero_log_summary.py nero_j2.npz      # periodo, jitter, latencias, retardo y ARX por articulación
```

`--firmware`: `DEFAULT` (≤ 1.10), `V111`, `V112`, `V120`, `V121` (`NeroFW` de pyAgxArm). Teclas (letra + Enter en la
terminal): `n` clutch, `e` paro electrónico (descenso amortiguado), `q` salir. El clutch empieza **abierto**.

Protecciones:

- **Sin salto al arrancar:** el primer comando es la postura medida, y esa postura pasa a ser la de reposo del
  espacio nulo de la IK. Sin esto, con el líder quieto, el espacio nulo reacomodaba el codo hasta 3° en 2 s.
- **Velocidad:** límite por articulación en el comando (`--max-speed-deg`, 60°/s).
- **Límites:** intersección de los del modelo y los del SDK (J6 hasta 50° en el SDK actual, 0.95 rad en el URDF).
- **Seguimiento:** si el brazo se atrasa más de `--max-track-err-deg` (20°), el comando deja de avanzar; a los 0.5 s
  se abre el clutch (colisión o atasco).
- **Líder perdido:** sin muestras por 0.25 s, el brazo se queda donde está.
- **Al salir no se deshabilita:** `disable()` quita la potencia y un brazo levantado caería. Queda sosteniendo su
  postura; para pararlo, el paro físico o `e`.

**El registro** (`.npz`) guarda, por ciclo, marcas de tiempo del host antes y después de escribir y de leer, el
comando, la medición, la marca de tiempo y la frecuencia del SDK y el estado del brazo. Es la entrada de la
identificación de lazo cerrado: referencia → posición medida.

**Identificación: usar excitación diseñada.** Con el brazo simulado de `--dry-run` (retraso de primer orden de
0.05 s y 0.02 s de retardo), el movimiento lento de la teleoperación no separa el retardo del polo: retardo 2 con
polo 0.68 y retardo 4 con polo 0.15 ajustan igual. El multiseno de `--excite` recupera el polo verdadero (0.683)
y el retardo (prueba `test_multisine_identifies_the_simulated_arm`).

Sin robot: `python scripts/nero_real_teleop.py --dry-run --duration 10` (el mismo lazo con un brazo simulado).

## Gemelo en MuJoCo (mientras no tengan la visualización de Isaac)

```bash
pip install mujoco usd-core
python scripts/build_mujoco_assets.py ~/PhyRC_2027_Challenge   # una vez: mallas reales del Stretch 4 (quedan locales)
python scripts/phyrc_mujoco.py teleop --mode single [--resync]   # + so101_stream.py, igual que con Isaac
python scripts/phyrc_mujoco.py teleop --mode dual --resync       # + dos streamers (--arm 0 / --arm 1)
python scripts/phyrc_mujoco.py policy --checkpoint checkpoint.pkl --base-mode optimized
python scripts/phyrc_mujoco.py replay output/policy_datasets/<run>/policy.hdf5 --demo demo_0
# sin pantalla (DGX headless):  MUJOCO_GL=egl python scripts/phyrc_mujoco.py replay ... --headless --frames out/
```

**Igual al reto:**
- el árbol cinemático, los ejes y los límites del Stretch 4 (de su USD) y las mallas, si se extraen localmente;
- las poses de inicio de los robots, las 4 mesas y el banco;
- las 5 cámaras de política con sus FOV y montajes del contrato. La overview va montada sobre el transform aleatorio del maniquí, como en Isaac;
- la aleatorización: maniquí con offset ≤ 10 cm y ±30°, camisa en una mesa al azar;
- la semántica de la acción (2,9): tasas, aceleraciones de la base, strafe positivo a la derecha en el backend, intención de pinza;
- las claves y formas de las observaciones.

Contra las 1,142 muestras de PhysX del ejemplo oficial, la pose de pinza y las yemas de los dedos del gemelo coinciden a ~1.5 µm. `Bridge`, `TPGMMPolicy` y `tpgmm.perception` corren sin cambios encima.

**No es igual:**
- no hay tela ni contactos (es cinemático);
- el maniquí es la figura de cápsulas de `body.py`;
- la camisa es un parche azul plano.

Sirve para practicar el teleop, depurar políticas y percepción y revisar grabaciones. No sirve para medir el éxito del vestido.

Las mallas no se incluyen en el zip, porque los assets del reto conservan sus propios términos (THIRD_PARTY.md). Sin ellas, la escena usa formas simples.

**Hallazgo del gemelo:** con el maniquí sin rotar, la cámara overview **no ve las mesas exteriores** (x = ±3.2 m). Si la camisa cae ahí, el marco `shirt` no se puede estimar en t = 0: habrá que buscarla girando un robot o con las cámaras de cabeza. Confírmenlo en Isaac.

## Aprender (base móvil incluida): TP-GMM por fases

```bash
# calibrar los marcos una vez, con una grabación hecha con --no-randomization
python scripts/inspect_frames.py output/policy_datasets/<run>/policy.hdf5 --calibrate frames_calibration.json
python scripts/inspect_frames.py output/policy_datasets/*/policy.hdf5 --calibration frames_calibration.json  # revisar los PNG
python scripts/annotate_body.py output/policy_datasets/<run>/policy.hdf5 --manual --out body_template.json
python -m tpgmm.train output/policy_datasets/*/policy.hdf5 --only-success --calibration frames_calibration.json \
       --body-template body_template.json
python scripts/make_submission.py checkpoint.pkl --speed 1.2 --base-mode optimized
```

- **Variables por robot:** punto de agarre en el mundo (xyz), **pose de la base (x, y, heading)** y muñeca (yaw, pitch, roll). Es decir, la base móvil se aprende junto con el brazo, y la IK de cuerpo completo reparte la tarea entre base, lift y brazo al ejecutar.
- **Fases:** cada cambio de pinza (de cualquiera de los dos robots) marca el fin de una fase. Se entrena un TP-GMM por fase, con los marcos {world, manikin, shirt}.
- **Marcos, solo con observaciones permitidas:** la cámara overview va montada en el mismo transform aleatorio que el maniquí. Las cabezas de los robots, que siempre arrancan en la misma pose, dan ese transform con una sola imagen de profundidad. La camisa, que es la única pieza azul, se ubica por color. **Pregunten en el foro si este estimador es aceptable antes de usarlo en un envío.**
- **Ejecución:** la política espera a que ambos robots converjan, dispara el evento de pinza y espera a que el agarre se asiente. `speed` mayor que 1 acelera la reproducción, lo cual importa porque se clasifica por puntos/segundo. `TPGMMPolicy(residual=...)` permite sumar una corrección aprendida (ACT/Diffusion o SAC residual) sobre la acción del TP-GMM.

## Qué está verificado y qué no

Verificado aquí (`python -m pytest -q`, 28 pruebas; las de render necesitan `MUJOCO_GL=egl` u `osmesa`):

- FK del Stretch contra los datos del reto.
- IK de ida y vuelta.
- Teleop con un controlador falso que reproduce la semántica documentada.
- **El hook pasando por el código real** `Policy.training_deferred` y `decode_action` del reto: sigue la pose relativa a menos de 1 cm, la tecla B, el teclado con prioridad sobre el leader y el armado de la pinza.
- Modo dual con follower, y **el intercambio con B y re-sync motorizado de ambos brazos** a través del grabador real: los robots no se mueven mientras los brazos viajan y se reenganchan sin salto.
- **La tecla M a través del grabador real:** percepción sobre un render sintético → cuerpo → optimización → la base llega a la pose óptima (menos de 2 cm y 3°).
- Optimizador de base: alineación con la extremidad, cero desplazamiento lateral, holgura con el cuerpo, separación entre robots, alcanzabilidad de cada muestra; distancia segmento–segmento contra fuerza bruta; levantamiento de keypoints 2D→3D.
- IK del NERO: menos de 5 mm y 2°.
- TP-GMM generalizando a marcos nuevos.
- El pipeline completo: HDF5 → entrenamiento → política, con 1.2 cm de error final en marcos que no vio en el entrenamiento (`base_mode='demo'`) y 0.8–2.6 cm con `base_mode='optimized'`.
- La percepción en renders sintéticos: unos 3 cm y menos de 1°. Sobre el render del gemelo MuJoCo con las mallas reales del Stretch: maniquí a 1–5 cm y menos de 0.5°; camisa a 5–8 cm cuando es visible.
- Gemelo MuJoCo: cinemática contra PhysX (µm), semántica de la acción y el Bridge del SO-101 manejándolo por UDP.
- El zip de envío cargado en un intérprete limpio.

**No verificado** (no hay Isaac, hardware ni GPU en este entorno):

- La carga real del hook dentro del contenedor.
- La lectura del SO-101 por USB con su versión de LeRobot.
- El signo de cada junta en su leader (revísenlo con `so101_stream.py --check`).
- Los umbrales de percepción con imágenes reales del simulador (revísenlos con `inspect_frames.py`).
- La plantilla del cuerpo y los radios de las cápsulas: son aproximaciones hasta que midan el maniquí con `annotate_body.py`.
- El movimiento de re-sync con los motores reales (velocidad y ganancias del bus Feetech).
