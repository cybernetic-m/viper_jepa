# Piano di refactoring — VIPER-JEPA

> Documento di lavoro redatto **prima** di toccare il codice.
> Descrive passo dopo passo cosa viene fatto, perché, e quali invarianti vanno protette.

**Data:** 2026-09-16 · **Branch di partenza:** `refactor_09_26` (working tree pulito, commit `d972533`)

> **Stato: eseguito.** Il piano è stato scritto per primo e poi applicato per intero.
> La §9 riporta i risultati di verifica effettivi e la §11 il bilancio misurato,
> non le stime iniziali. Tutte le modifiche sono nel working tree, senza commit:
> `git diff --cached` per rivederle, `git reset --hard d972533` per annullarle.

---

## 1. Obiettivi

1. Eliminare la duplicazione da "versioning per copia-incolla" (file `_2`, `_3`, … `_7`).
2. Riprogettare l'albero delle cartelle in un package Python installabile.
3. Introdurre best practice: package `src/`, configurazione tipizzata, docstring su ogni funzione pubblica, niente `sys.path` hack sparsi, niente costanti magiche.
4. **Mantenere il codice piccolo**: ogni riga che resta deve servire. Nessun layer di astrazione aggiunto "per il futuro".
5. Documentare: `docs/` + README aggiornato.

### Vincolo trasversale

> Il refactoring **non deve cambiare il comportamento numerico** del modello né rendere illeggibili i checkpoint e i dati già prodotti.

---

## 2. Diagnosi dello stato attuale

**Metriche:** 45 file `.py`, 7.294 righe di Python (di cui 901 in `old/`), + un notebook da 23.834 righe (704 KB).

### 2.1 Duplicazione per copia-incolla

| Famiglia | File | Differenza reale fra le varianti |
|---|---|---|
| `training_policy{,2..7}.py` | **7** (~1.250 righe) | Solo l'import del modello/dataset e 3-4 chiavi di config. Il `diff` fra la v6 e la v7 è di **9 righe**. |
| `model/TransformerActionJEPA{,2..6}.py` | **6** (~1.075 righe) | Evoluzione incrementale. **La v6 è il superset**: le modalità di aggregazione configurabili (`CMA`/`GAP`/`MAX`) rendono la v1-v3 casi particolari della v6. |
| `Dataset/PolicyDataset{,2,3}.py` | **3** (~355 righe) | La v3 aggiunge `vision_target` e rinomina `T` → `action_chunk_size`. |
| `training/train{,3}.py` | **2** (450 righe) | `diff` = **2 righe** (l'import + una riga vuota). |
| `training/one_epoch{,3}.py` | **2** (420 righe) | La v3 aggiunge la loss del predictor e **corregge un bug** (vedi §7.1). |
| `eval{,2}.py` | **2** (576 righe) | v1 valuta actor e refiner separatamente, v2 la loro media. Stessa identica rollout loop. |

Sommando: **~4.100 righe su 6.400 (64%) sono duplicati o versioni superate.**

### 2.2 Codice morto

- `old/` (5 file, 901 righe): copie archiviate, già nella storia git.
- `model/MLPActionJEPA.py` (169 righe): importato solo da `old/training_policy.py`.
- `Dataset/LiberoDataset.py` (109 righe): nessun import in tutto il repo; lavora su un formato `processed_data` non più prodotto.
- `utils/utils.py::demo_animator` (~100 righe): mai chiamata; legge una chiave `ee_states` che il resampling non salva più (salva `joint_states`) → sarebbe comunque rotta.
- `utils/utils.py`: ~150 righe di `process_data`/`dataset2path` dentro una stringa `'''...'''` (dataset DROID/Bridge, non più usati).
- `TransformerActionJEPA*._init_weights`: definita, mai applicata (`self.apply(...)` è commentato). Il ramo `isinstance(layer, nn.Parameter)` non potrebbe comunque mai scattare, perché `nn.Module.apply` visita moduli, non parametri.
- `experiment_policy.ipynb`: 3 celle di inference che replicano `eval.py`/`eval2.py`.
- Attributo `model.use_backbone = True` assegnato in `eval*.py` e nel notebook: il modello attuale non lo legge (era di `MLPActionJEPA`).

### 2.3 Script rotti

| File | Problema |
|---|---|
| `utils/preprocess_data.py` | Apre `'../config_policy.json'` → **il file non esiste** (si chiama `config/config_training_policy.json`). Legge inoltre `config['dataset_type_preprocessing']`, chiave assente. |
| `utils/download_models.py` | Legge `paths['target_dir']` ma `config/config_path.json` espone `checkpoints_path`. → `KeyError` immediato. Il path del config è inoltre relativo alla CWD. |
| `utils/resample_data.py` | Legge `config['datasets_resampling']` in `DATASETS` e poi **ignora la variabile**, iterando su `["libero_90"]` hard-coded. |

### 2.4 Attrito strutturale

- **6 file** ripetono lo stesso blocco di `sys.path.insert` per trovare `LIBERO`, `jepa-wms` e `model/`.
- Path hard-coded dentro il codice: `'results/policy/2026_06_26__15_38/best_model.pth'`, `'./results/results_alcor_9/2026_06_27__18_08'`, `'./resampled_data'`, `"facebook/vjepa2-vitg-fpc64-256"`, `max_steps = 250`, `n_tasks = 10`, `total_episodes_per_task = 50`.
- Chiavi di config lette e mai usate (`max_length`, `policy`) o mai lette affatto (`vision_dim`, `language_dim`, `action_dim`, `joint_dim`): il modello usa i propri default. **Modificare `model_config.json` oggi non ha effetto su quei valori** — è una trappola silenziosa.
- La costante `256` (patch per frame) compare come letterale in `TransformerActionJEPA6.forward` (`z_obs[:, -256:, :]`), in `LiberoDataset` e in `utils.py`.
- Commenti misti italiano/inglese, a volte contraddittori rispetto al codice (es. in `train3.py` un commento descrive uno scheduler `SequentialLR` con warmup che **non è quello istanziato**: il codice usa un `CosineAnnealingLR` semplice).
- `.gitignore` contiene `data` non ancorato: **ignorerebbe qualsiasi cartella chiamata `data/` a ogni livello**, inclusa una futura `src/viper_jepa/data/`. Da correggere in `/data/`.

---

## 3. Decisioni concordate

| Tema | Scelta |
|---|---|
| Pipeline pre-training del predictor | **Mantenuta** + aggiunto l'entrypoint mancante `scripts/train_predictor.py` |
| `experiment_policy.ipynb` | **Eliminato** (la CLI di eval copre tutto) |
| Struttura | **Package `src/viper_jepa/` + `scripts/`**, installabile con `pip install -e .` |
| Configurazione | **JSON + dataclass tipizzate + override da CLI** |
| Lingua | `docs/plan.md` in italiano; codice, docstring, `docs/` e README in **inglese** (repo pubblico) |

---

## 4. Struttura di destinazione

```
viper_jepa/
├── pyproject.toml              # packaging + metadata + config ruff
├── requirements.txt            # dipendenze runtime (deduplicate)
├── README.md
├── LICENSE
├── .gitignore                  # corretto: /data/ ancorato
├── configs/
│   ├── paths.json              # checkpoint, dataset, output
│   ├── model.json              # iperparametri architettura
│   └── training.json           # iperparametri ottimizzazione
├── docs/
│   ├── plan.md                 # questo documento
│   ├── README.md               # indice della documentazione
│   ├── architecture.md         # modello, flusso dei tensori, shape
│   ├── data.md                 # pipeline dati: resampling, cleaning, dataset
│   ├── training.md             # loop, loss, metriche, scheduler
│   ├── evaluation.md           # rollout LIBERO, success rate
│   ├── configuration.md        # ogni chiave di config documentata
│   └── assets/
├── patches/
│   └── libero_benchmark_init.py   # ex fix/__init__.py (fix torch.load 2.6+)
├── assets/
│   └── cleaning_labels/*.json  # ex cleaning_datasets/*.json (labeling umano)
├── scripts/                    # entrypoint CLI, uno per operazione
│   ├── download_models.py
│   ├── resample_data.py
│   ├── clean_data.py
│   ├── train_policy.py
│   ├── train_predictor.py
│   ├── evaluate.py
│   └── plot_metrics.py
├── src/viper_jepa/
│   ├── __init__.py
│   ├── config.py               # dataclass + load/merge/override CLI
│   ├── third_party.py          # UNICO punto che tocca sys.path (jepa-wms, LIBERO)
│   ├── data/
│   │   ├── policy_dataset.py
│   │   ├── predictor_dataset.py
│   │   ├── resampling.py       # HDF5 LIBERO -> .pt
│   │   └── cleaning.py         # cleaning automatico + manuale
│   ├── models/
│   │   ├── action_jepa.py      # il modello unificato (ex v6)
│   │   ├── aggregation.py      # CMA / GAP / MAX in un solo posto
│   │   └── encoders/
│   │       ├── vjepa.py · clip.py · predictor.py · mlp.py
│   ├── training/
│   │   ├── epoch.py            # un'epoca (policy + predictor)
│   │   ├── trainer.py          # ciclo multi-epoca, checkpoint, CSV
│   │   ├── metrics.py          # MAE/cosine + accumulatore
│   │   └── schedules.py        # pesi delle loss (ex get_loss_weights)
│   ├── evaluation/
│   │   └── libero.py           # rollout + success rate unificati
│   └── utils/
│       ├── runtime.py          # scelta device + seed
│       ├── video.py            # draw_text, salvataggio gif/mp4
│       └── plotting.py         # curve di training + barplot success rate
└── tests/                      # smoke test senza GPU/dati
```

---

## 5. Mappa di migrazione

| Origine | Destinazione | Nota |
|---|---|---|
| `training_policy7.py` | `scripts/train_policy.py` | Le altre 6 varianti eliminate |
| `model/TransformerActionJEPA6.py` | `src/viper_jepa/models/action_jepa.py` | Le altre 5 eliminate |
| `model/modules/*.py` | `src/viper_jepa/models/encoders/*.py` | Rinominati in snake_case |
| `Dataset/PolicyDataset3.py` | `src/viper_jepa/data/policy_dataset.py` | Le altre 2 eliminate |
| `Dataset/PredictorDataset.py` | `src/viper_jepa/data/predictor_dataset.py` | |
| `training/train3.py` | `src/viper_jepa/training/trainer.py` | |
| `training/one_epoch3.py` | `src/viper_jepa/training/{epoch,metrics}.py` | Metriche estratte |
| `training/get_loss_weights.py` | `src/viper_jepa/training/schedules.py` | Ricollegato (vedi §7.3) |
| `eval.py` + `eval2.py` | `src/viper_jepa/evaluation/libero.py` + `scripts/evaluate.py` | Fusi con flag `--heads` |
| `utils/utils.py::resample_data` | `src/viper_jepa/data/resampling.py` | |
| `utils/utils.py::draw_text` | `src/viper_jepa/utils/video.py` | |
| `cleaning_datasets/*.py` | `src/viper_jepa/data/cleaning.py` + `scripts/clean_data.py` | |
| `cleaning_datasets/*.json` | `assets/cleaning_labels/` | Dati di labeling umano: **si conservano** |
| `utils/plots.py` + `plot.py` | `src/viper_jepa/utils/plotting.py` + `scripts/plot_metrics.py` | |
| `utils/download_models.py` | `scripts/download_models.py` | Bug §2.3 corretto |
| `fix/__init__.py` | `patches/libero_benchmark_init.py` | |
| `libero_goal_sr_barplot.png` | `docs/assets/` | Artefatto generato, fuori dalla radice |
| `old/`, `model/MLPActionJEPA.py`, `Dataset/LiberoDataset.py`, `utils/preprocess_data.py`, `utils/utils.py::demo_animator`, `experiment_policy.ipynb` | **eliminati** | Recuperabili da git |

---

## 6. Esecuzione passo per passo

### Fase 0 — Rete di sicurezza
- Verificare working tree pulito e annotare il commit di partenza (`d972533`) per un eventuale `git diff`/rollback.
- **Nessun commit automatico**: il refactor resta nel working tree, la revisione è dell'utente.

### Fase 1 — Scheletro e packaging
1. Creare `src/viper_jepa/` con i sottopackage e i relativi `__init__.py`.
2. Scrivere `pyproject.toml` (setuptools, `packages.find` su `src/`, metadata, configurazione `ruff`).
3. Deduplicare `requirements.txt` (`numpy==1.26.4` compare due volte) e aggiungere `huggingface_hub`, usato da `download_models.py` ma mai dichiarato.
4. Correggere `.gitignore`: `data` → `/data/`, `lib/` → `/lib/`, stesso trattamento per `results`/`checkpoints`.

### Fase 2 — Configurazione tipizzata
1. `config.py`: dataclass `ModelConfig`, `TrainingConfig`, `PathsConfig`, `ExperimentConfig`.
2. `from_json()` che **ignora con warning le chiavi sconosciute** → i `config.json` salvati nei checkpoint vecchi (con `policy`, `finetuned_pred`, `aggregation_mode`) restano leggibili.
3. `add_cli_overrides(parser)` / `apply_overrides(args)`: ogni campo diventa un flag (`--epochs`, `--batch-size`, …) generato dalla dataclass, così non c'è una lista di flag da mantenere a mano.
4. Ricollegare le chiavi oggi ignorate (`vision_dim`, `language_dim`, `action_dim`, `joint_dim`, `max_length`) così che modificarle abbia davvero effetto.

### Fase 3 — Modello
1. Portare la v6 in `models/action_jepa.py`, **preservando i nomi degli attributi** (vedi §8).
2. Estrarre i due blocchi `if/elif` di aggregazione — oggi identici, copiati due volte — in `aggregation.py::aggregate_tokens(tokens, mode, query=None)`, con `raise ValueError` sulle modalità sconosciute (oggi una modalità errata produce un `UnboundLocalError` a 40 righe di distanza).
3. Sostituire il letterale `256` con `self.predictor.tokens_per_frame` (derivato da `grid_h * grid_w`).
4. Portare i 4 encoder in `models/encoders/`, rimuovendo i blocchi `if __name__ == "__main__"` commentati.
5. `third_party.py`: unico posto che manipola `sys.path`, invocato da `encoders/predictor.py`. Tenta prima l'import normale e ricorre al path solo se fallisce.
6. Eliminare `_init_weights` (mai applicata) e `MLPActionJEPA`.
7. Sostituire `print_model_info()` (12 `print` a mano) con un riepilogo compatto che riporta anche il conteggio dei parametri allenabili vs totali — informazione oggi assente e utile con un backbone congelato.

### Fase 4 — Dati
1. `policy_dataset.py` dalla v3, con docstring che documenta **il formato del dizionario restituito e le shape**.
2. Estrarre la logica di padding duplicata (frame iniziali e azioni finali) in due helper privati.
3. `predictor_dataset.py`: rimuovere il codice commentato, parametrizzare lo stride `4` hard-coded.
4. `resampling.py`: la funzione da `utils.py`, con i path presi dal config invece che ricostruiti.
5. `cleaning.py`: unione di automatico + manuale; i magic number delle hitbox del mouse (`50 <= x <= 230 …`) diventano costanti nominate.

### Fase 5 — Training
1. `metrics.py`: `action_metrics(pred, target, prefix)` → dict. Elimina le 10 variabili accumulatore ripetute a mano per actor e refiner (~60 righe → ~20).
2. `epoch.py`: un'epoca di policy e una di predictor, che condividono l'accumulatore.
3. `trainer.py`: ciclo multi-epoca, checkpoint del migliore, CSV delle metriche. Correggere i commenti che descrivono uno scheduler diverso da quello usato.
4. `schedules.py`: `get_loss_weights` **ricollegata** come opzione di config (vedi §7.3).

### Fase 6 — Valutazione
1. `evaluation/libero.py`: una `rollout_episode()` e una `evaluate_suite()` condivise.
2. Flag `--heads actor refiner average`: copre in un solo comando ciò che oggi richiede due script distinti.
3. Rendere parametrici `max_steps`, `n_tasks`, `episodes_per_task`, `max_videos_per_task`, `render_camera`.
4. Il path del modello diventa un argomento posizionale invece di una costante da editare nel sorgente.

### Fase 7 — Script CLI
Sette entrypoint sottili (ciascuno: parse args → costruisci config → chiama la libreria), tutti con `--help`. Nessuna logica di dominio dentro `scripts/`.

### Fase 8 — Documentazione
`docs/` (indice, architettura, dati, training, valutazione, configurazione) + README riscritto con quickstart, struttura e tabella dei comandi.

### Fase 9 — Verifica
Vedi §9.

---

## 7. Bug trovati e come li tratto

### 7.1 Metrica dell'actor calcolata sulle predizioni del refiner
In `training/one_epoch.py:65`:
```python
actor_cosim_ori = F.cosine_similarity(refiner_pred_ori, target_ori, dim=-1).mean()
#                                     ^^^^^^^ dovrebbe essere actor_pred_ori
```
La colonna `actor_cosim_ori` era quindi una copia di `refiner_cosim_ori`. **Già corretto in `one_epoch3.py`**, che è la versione che tengo → nessuna azione, ma è utile saperlo quando si rileggono le metriche degli esperimenti più vecchi.

### 7.2 Script rotti (§2.3)
`download_models.py` e `resample_data.py` vengono corretti (chiavi di config giuste, path risolti rispetto alla radice del progetto, la lista di dataset letta davvero dal config).
`preprocess_data.py` viene **eliminato**: produce il formato `processed_data` che nessun dataset attuale legge più, ed è rotto in tre punti diversi.

### 7.3 `get_loss_weights` scollegata
La chiamata è commentata in `train3.py:49` e sostituita da `lambda_actor = lambda_refiner = 1.0` hard-coded.
→ La ricollego come `"loss_weight_schedule": "constant" | "curriculum"` in `training.json`, con **default `constant`**: il comportamento di oggi resta identico, ma la funzione torna raggiungibile invece di essere cancellata.

### 7.4 Modalità di aggregazione non valida
Se `aggregation_mode_actor` non è una fra `CMA`/`GAP`/`MAX`, nessun ramo assegna `z_obs_context` e l'errore emerge come `UnboundLocalError` molto più avanti. → validazione esplicita nel costruttore.

### 7.5 `pre_trained_model` obbligatorio
`training_policy7.py` carica *sempre* un checkpoint da un path hard-coded: senza quel file lo script non parte, e non c'è modo di allenare da zero. → diventa `--resume-from PATH`, opzionale.

---

## 8. Invarianti da preservare

Queste sono le cose che **non devono rompersi**; le verifico esplicitamente.

1. **Nomi dei parametri del modello.** I checkpoint sono salvati come `state_dict`, e le chiavi sono i nomi degli attributi. Restano invariati, byte per byte:
   `vision_backbone.*`, `language_backbone.*`, `predictor.predictor.*`, `vision_proj`, `language_proj`, `joint_proj`, `action_token`, `actor.*`, `refiner.*`, `actor_head.*`, `refiner_head.*`.
   → **i `best_model.pth` esistenti continuano a caricarsi.**
2. **Formato del checkpoint**: `{'epoch', 'model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict', 'training_config', 'model_config'}`, e il `config.json` affiancato con la struttura `{'training': …, 'model': …}`.
3. **Formato dei dati su disco**: i `.pt` in `resampled_data/<dataset>/<task_id>/data/` conservano le chiavi `frames`, `text_instruction`, `joint_states`, `actions`. → **non serve rigenerare i ~100 GB di dataset.**
4. **Semantica numerica**: stessa loss (L1), stesso ottimizzatore (AdamW), stesso scheduler (`CosineAnnealingLR`, `eta_min=1e-6`), stesso `clip_grad_norm_(1.0)`, stessi pesi delle loss di default (1.0/1.0), stesso split 70/20/10.
5. **Etichette di cleaning umano**: i 4 JSON (2.004 righe di labeling manuale) si spostano ma non si toccano.

---

## 9. Verifica — risultati effettivi

Trasparenza sui limiti: su questa macchina **non ci sono LIBERO, i checkpoint, né i dataset**, e l'env `uni_env` ha `torch`/`numpy`/`pandas`/`matplotlib` ma **non** `transformers`, `h5py`, `cv2`, `imageio`, `libero`.

### 9.1 Equivalenza col codice pre-refactor ✅

Il controllo più importante. Ho estratto da git il modello e il dataset originali (commit `d972533`), ho sostituito i backbone con stub deterministici, e ho costruito le due versioni **fianco a fianco**:

| Verifica | Esito |
|---|---|
| Chiavi di `state_dict` identiche | ✅ **93 chiavi**, identiche |
| Un checkpoint vecchio si carica nel nuovo modello con `strict=True` | ✅ zero chiavi mancanti o inattese |
| `actor_action` identica | ✅ `max|old-new| = 0` |
| `refiner_action` identica | ✅ `max|old-new| = 0` |
| `z_pred` identico | ✅ `max|old-new| = 0` |
| `PolicyDataset`: numero di finestre | ✅ identico |
| `PolicyDataset`: tutti i campioni (chiavi, shape, valori) | ✅ identici, bordi di padding inclusi |

**Conclusione: i `best_model.pth` esistenti continuano a caricarsi e il modello produce esattamente gli stessi numeri.** Il refactoring non ha cambiato il comportamento.

### 9.2 Altri controlli eseguiti

| Livello | Esito |
|---|---|
| Sintassi (`ast.parse` su tutto) | ✅ 35/35 file |
| Grafo degli import interni (controllo statico dei simboli) | ✅ 0 simboli irrisolti |
| Import a runtime dei 12 moduli le cui dipendenze sono presenti | ✅ |
| Test unitari `tests/test_viper_jepa.py` | ✅ **14/14** |
| Lint `ruff check` (E, F, W, I, UP, B, SIM) | ✅ pulito |
| Formattazione `ruff format` | ✅ applicata |
| Override da CLI (flag scalari, booleani, liste; nessun flag ⇒ identico al JSON) | ✅ |
| `--help` di ogni script | ✅ per i 2 eseguibili qui; gli altri 5 si fermano su una dipendenza assente, non su un errore del codice |
| `pyproject.toml`: scoperta dei package | ✅ 7 package sotto `src/` |

### 9.3 Cosa resta da verificare all'utente

Un training reale di pochi step e un rollout su LIBERO, sulla macchina che ha GPU, dati e checkpoint. Nulla di ciò che si può controllare senza quelle risorse è rimasto non controllato.

### 9.4 Bug trovato durante la verifica

`third_party.py` usava `importlib.util.find_spec`, che solleva `ValueError` se il modulo è già in `sys.modules` senza `__spec__` (capita con i namespace package e con i mock). Corretto con un probe che controlla prima `sys.modules` e cattura sia `ImportError` che `ValueError`.

## 10. Fuori scope

Volutamente **non** faccio queste cose, per non gonfiare il repo:

- Niente framework di training (Lightning/Accelerate): il loop attuale è chiaro e sotto controllo.
- Niente logger di esperimenti (W&B/TensorBoard): il CSV attuale è sufficiente per un lavoro di tesi.
- Niente type hints esaustivi su ogni variabile locale: firme pubbliche sì, resto no.
- Niente suite di test completa: solo smoke test che girano senza GPU. Testare davvero il modello richiede i pesi.
- Niente CI: un workflow GitHub che non può installare LIBERO né scaricare 100 GB darebbe solo falsa sicurezza.
- Niente modifica dell'architettura o degli iperparametri: **il refactoring non è il posto dove cambiare i risultati.**

---

## 11. Bilancio — misurato

Le righe sono contate distinguendo **codice eseguibile** da **docstring e commenti** (le righe vuote sono escluse), così il confronto non è falsato dalla documentazione aggiunta.

| | Prima (escluso `old/`) | Dopo | Δ |
|---|---|---|---|
| File `.py` | 38 | 34 (+1 di test) | −11% |
| **Righe di codice eseguibile** | **4.221** | **1.943** | **−54%** |
| Righe di docstring/commento | 635 | 1.101 | **+73%** |
| Notebook | 23.834 righe (704 KB) | — | eliminato |
| Entrypoint da editare a mano per lanciare un esperimento | 7 script + costanti nel sorgente | 1 CLI + file di config | |
| Punti che manipolano `sys.path` | 6 | 1 (+1 nel bootstrap dei test) | |
| Script rotti | 3 | 0 | |
| Test | 0 | 14, eseguibili senza GPU né dati | |
| Documentazione | README incompleto | README + 6 documenti (~1.000 righe) | |

**Metà del codice, quasi il doppio della documentazione, comportamento numerico invariato.**

---

## Appendice A — Modifiche successive al piano (2026-09-17)

Cambiamenti richiesti dopo l'esecuzione del piano. Registrati qui perché rendono obsoleti alcuni punti sopra (§4 elenca ancora `requirements.txt`, §6 Fase 1 parla di deduplicarlo).

### A.1 Da `requirements.txt` a `pyproject.toml` + uv

`requirements.txt` **eliminato**. Le dipendenze vivono ora in `[project.dependencies]`, gli strumenti di sviluppo in `[dependency-groups] dev` (PEP 735).

Ripulendo l'elenco è emerso che **5 pacchetti dichiarati non erano importati da nessuna parte**: `torchvision`, `timm`, `scipy`, `scikit-learn`, `seaborn` (`scipy` serviva a `demo_animator`, `seaborn` al vecchio stile dei grafici — entrambi eliminati dal refactor). Altri due, `robosuite` e `bddl`, sono dipendenze di LIBERO e non nostre: le tira LIBERO. **Da 17 dichiarazioni a 10**, esattamente i moduli che il codice importa davvero.

I pin esatti (`numpy==1.26.4`, `torch==2.10.0`, …) sono diventati **floor** (`numpy>=1.26`, `torch>=2.6`). Non è un allentamento: con uv la riproducibilità sta in `uv.lock`, che fissa le versioni esatte e va committato. Il pin `numpy==1.26.4` era inoltre **superato** — nasceva dal vincolo `numpy<2` di robosuite, ma l'intero stack risolve e funziona con numpy 2.5.3 (verificato).

Verificato: `uv sync` installa 85 pacchetti, i 14 test passano e `ruff` è pulito dentro `.venv`.

### A.2 LeRobot al posto di LIBERO — indagine

Esito: **LeRobot non sostituisce LIBERO, lo incapsula** (`hf-libero` è una sua dipendenza opzionale). Adottare LeRobot per intero costerebbe Python ≥3.12 e i suoi vincoli su numpy/torch, e il dataset pre-convertito `HuggingFaceVLA/libero` ha `observation.state` a **8 dimensioni non documentate**, mentre il modello è condizionato sui **7 giunti** — non è uno scambio a parità.

È invece interessante il solo `hf-libero`: LIBERO pip-installabile, stessa API. Verificato in un ambiente pulito:

- `import libero`, `benchmark.get_benchmark_dict()`, `get_task()`, `get_libero_path()` funzionano identici;
- `get_task_init_states(0)` restituisce `(50, 110)` **senza errori su torch 2.14** → **`patches/libero_benchmark_init.py` non servirebbe più**;
- risolve con numpy 2.5.3 e torch 2.14.
- Non verificato: la creazione dell'ambiente MuJoCo (`ControlEnv`), fallita nel sandbox per mancanza di OpenGL, non per un problema del pacchetto.

**Decisione: si resta sul clone di LIBERO + patch.** Il setup attuale funziona sulla macchina di training e non vale la pena rischiare di romperlo per un guadagno di sola comodità di installazione. `patches/libero_benchmark_init.py` resta necessario.

Stessa conclusione per il dataset pre-convertito: si continua con il resampling locale, che produce i 7 giunti su cui il modello è condizionato.

Se in futuro si volesse riaprire il tema, i due punti da verificare sono: che `ControlEnv` costruisca l'ambiente MuJoCo con `hf-libero`, e cosa contengano davvero le 8 dimensioni di `observation.state`.
