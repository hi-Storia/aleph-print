# alephprint — dalla cattura Aleph al modello stampabile in 3D

## Scopo

Trasformare una cattura Aleph (`mesh.glb` fotogrammetrico di Google Earth + `map.osm`) in un modello urbano stampabile in 3D con FDM: edifici geometricamente regolari, terreno con base piana, elementi storici leggibili, file STL chiusi. Il contesto d'uso è didattico (progetto Hi-Storia, stampa in classe): chi lo usa non è uno sviluppatore. Le texture non interessano.

Tutto è locale e deterministico: nessun servizio esterno, nessun modello di IA nel calcolo.

## Direzione

- **Standalone**: deve funzionare per chi non ha Blender, bash o Python installati. Blender non è una dipendenza e non deve tornarlo.
- **Plugin di Aleph**: fatto. Il sistema di plugin sta nel ramo `plugins` del fork https://github.com/colarelli/Aleph (clone in `D:\pyforge\Aleph`, guida in `docs/plugins.md`); la richiesta di pull al progetto originale la fa l'utente a mano. Il collegamento è l'entry point `alephgeo.plugins` di `pyproject.toml`, che porta a `plugin.py`: da lì Aleph ricava il comando `alephgeo print CATTURA` e il modulo "3D print" della dashboard. Il resto del pacchetto non importa Aleph.
- **Eseguibile**: fatto con PyInstaller in modalità cartella (vedi "Eseguibile"). Manca un installatore o uno zip da distribuire.

## Origine

Il pacchetto è il porting del percorso di stampa degli script sperimentali in `D:\pyforge\Aleph\captures\aleph-20261113T111232Z-bujaw6_d\recon\` (ignorati da git, lasciati intatti come riferimento). Là restano l'esperimento su un singolo edificio, i render con Blender, le immagini di debug e la storia del metodo: `recon/REPORT.md` e `recon/docs/DEVELOPMENT_STATE.md` (decisioni, esperimenti falliti, limiti).

Il porting è stato verificato su quella cattura: cache e piano di stampa uguali a quelli di `recon/out/`, STL identici byte per byte a quelli dell'attuale `fuse_tiles.py` sullo stesso piano.

## Uso

Ambiente: il venv `recon/.venv` della cattura qui sopra (Python 3.13, numpy, scipy, shapely, pillow, manifold3d, più pyinstaller), dove il pacchetto è installato in modalità modificabile. Lo è anche, con Aleph, in `D:\pyforge\Aleph\.venv` (Python 3.12): lì si prova come plugin, e le modifiche ai sorgenti valgono subito. Il progetto non ha ancora un venv proprio.

```powershell
alephprint.exe                                        # interfaccia web locale (anche con doppio clic)
alephprint.exe CATTURA --ui                           # interfaccia già aperta su una cattura
alephprint.exe CATTURA --width-mm 640 --nozzle 0.4    # riga di comando
alephgeo print CATTURA --width-mm 640 --nozzle 0.4    # come plugin, con i due pacchetti nello stesso ambiente
```

## Eseguibile

Da `D:\pyforge\aleph-print`, con il Python del venv:

```powershell
python -m PyInstaller --noconfirm --clean --name alephprint --onedir --console --add-data "alephprint/ui.html;alephprint" --add-data "alephprint/viewer.js;alephprint" --exclude-module matplotlib --exclude-module PyInstaller launcher.py
```

Il risultato è la cartella `dist\alephprint\` (circa 146 MB): si distribuisce intera, `alephprint.exe` non funziona senza `_internal\`. `build\`, `dist\` e `alephprint.spec` sono prodotti della costruzione. La finestra di console resta volutamente: mostra l'indirizzo e chiuderla è il modo di uscire.

Tre punti del codice esistono per l'eseguibile e vanno riprovati a ogni costruzione: `multiprocessing.freeze_support()` in `__main__` (il calcolo dell'interfaccia è un processo figlio), `--pick-folder` (la finestra di scelta cartella rilancia l'eseguibile stesso), `ui.html` e `viewer.js` come dati accanto a `ui.py`.

I risultati vanno in `CATTURA/print/`: cache della cattura (`scene.npz`, `rasters.npz`, `extras.json`, `aqueduct.npz`) e una cartella `print_<tag>/` per combinazione di parametri (`plan.json`, `fields.npz`, `build.json`, STL). Il plugin aggiunge `preview.html` accanto agli STL e Aleph scrive `print/result.json`. I file della cattura non vengono mai modificati.

## Architettura

Un solo punto d'ingresso: `alephprint.build(capture, Params, out, log, progress)`. CLI, interfaccia e plugin chiamano quello.

| File | Responsabilità |
|---|---|
| `__init__.py` | `build`: prepara le cache, pianifica, fonde; `closed`: quando un pezzo è un solido chiuso |
| `params.py` | i parametri: `Options` (scelte dell'utente) e `Params` (più `only` e `reuse`), con i controlli |
| `plugin.py`, `preview.html` | il plugin di Aleph e la pagina di anteprima che allega agli STL |
| `__main__.py` | riga di comando, generata dai campi di `Params`; `--ui`; `--pick-folder` (processo ausiliario dell'interfaccia) |
| `capture.py` | lettura GLB/OSM, sistema di coordinate, contorno dell'area catturata |
| `scene.py` | cache che dipendono solo dalla cattura: mesh saldata, raster di quote, terreno nudo, verde |
| `geom.py`, `reconstruct.py`, `stepped.py` | ricostruzione di un edificio: piani di facciata e falde, oppure tetto regolare per parti |
| `aqueduct.py` | srotolamento e misura lungo la linea OSM (`survey`, in cache), muro e arcate regolari; saltato se OSM non ha `historic=aqueduct` |
| `plan.py` | piano di stampa: scala, dettaglio, edifici, rilievi, strade, alberi, piastrelle |
| `fuse.py` | tutta la geometria solida con Manifold: booleane, fusione, taglio, STL, verifica |
| `ui.py`, `ui.html` | server locale (solo 127.0.0.1) e pagina: opzioni, avanzamento, interruzione, anteprima 3D |
| `viewer.js` | vista 3D dei pezzi, comune a `ui.html` e `preview.html` |

## Convenzioni e vincoli

- Coordinate di lavoro: metri, x est, y nord, z su, origine al centro del riquadro. Il GLB è x est, y su, z sud. OSM si proietta con lo stesso frame sferico di Aleph (`capture.lonlat_to_enu`).
- Tre parametri di stampa governano tutto: larghezza del modello, ugello, piatto. Da essi derivano scala, dettaglio minimo (2 passate di ugello) e piastrelle. Ciò che è sotto il dettaglio minimo si toglie, non si approssima.
- Gli STL sono in millimetri, fondo piano su z = 0, e devono superare `check_stl`: zero spigoli aperti, condivisi da più di due facce o orientati male.
- Le booleane sui solidi di stampa si fanno solo con `manifold3d`.
- `params.py` è l'unica descrizione dei parametri (valore predefinito, aiuto, etichetta, unità, scelte, controlli). Un'opzione nuova si aggiunge a `Options`: riga di comando, comando e modulo di Aleph la ricevono da soli; va aggiunta a mano solo in `ui.html`. Le chiavi dei metadati sono quelle di `alephgeo.plugins.option`. Il file non deve importare niente di pesante, perché Aleph lo legge a ogni avvio.
- Il codice e i messaggi di log sono in inglese; i testi dell'interfaccia in italiano. L'avanzamento è un dato, non testo da interpretare: `progress(fase, fatti, totale)`. `STAGES` in `ui.py` traduce le fasi; una fase che non c'è compare in inglese.
- Il calcolo si interrompe in due modi: dall'interfaccia, che lo esegue in un processo figlio (`ui.child`), uccidendolo; da Aleph, con un'eccezione sollevata da `progress` (un `KeyboardInterrupt`: non catturare mai `BaseException` nel calcolo). `progress` va quindi chiamato spesso; oggi il silenzio più lungo è di circa 5 secondi. In entrambi i casi ogni scrittura deve reggere a un'interruzione in qualsiasi punto. Cache e `plan.json` si scrivono con un nome provvisorio e si rinominano; `build.json` si cancella prima di toccare la cartella e si riscrive per ultimo. Una cartella `print_<tag>` vale come finita solo se lo contiene.
- Controlli dopo il taglio (`fuse`, per ogni pezzo): una parte tagliata dal bordo si tiene solo se la sua impronta è larga almeno il dettaglio minimo in qualche punto, altrimenti si toglie da quel pezzo; ciò che dopo la fusione non è unito al solido principale (sospeso) si toglie. Il modello diviso quindi non è il pezzo unico segato: `build.json` elenca in `removed` cosa è stato tolto, dove e perché.
- Con `reuse` gli edifici si riprendono dal piano più recente con la stessa larghezza e lo stesso ugello (dipendono solo da quelli). L'interfaccia e il plugin lo attivano sempre.
- I pezzi si scrivono con un nome provvisorio e sostituiscono quelli di prima, tutti insieme, solo a modello finito: un calcolo fallito o interrotto lascia intatti gli STL precedenti. In quel momento si tolgono anche i pezzi di un altro piatto e la vecchia anteprima; altri file nella cartella non si toccano.
- `manifold3d` è fissato alla serie 3.x (`pyproject.toml`): la 4.0 ha riscritto la parte 2D e tolto `FillRule`. Per passarci vanno riconfrontate le impronte.
- Un'area disegnata (poligono in `manifest.json`) si taglia lungo il contorno, `outline` in `plan.json`: fuori non c'è mesh e riempirla sarebbe inventare. Per un rettangolo `outline` è nullo.
- Il generatore casuale è uno per piano e passa da un edificio all'altro: cambiare l'ordine degli edifici, o calcolarli in parallelo, cambia gli STL.
- I dati riassuntivi di `plugin.py` sono in ASCII: il comando li stampa, e certi terminali non mostrano altro.
- L'anteprima è WebGL2 scritto a mano e la pagina non carica nulla dalla rete: niente librerie JavaScript esterne.
- Windows + PowerShell. Codice minimale, nessuna retrocompatibilità, test solo se servono davvero (come in `AGENTS.md` di Aleph).

## Principi

- **Non inventare.** Ogni elemento deve avere un supporto misurato (mesh, texture, OSM). La regolarizzazione è ammessa se dichiarata e guidata dalle misure.
- **Ripiego a gradini, con criterio di accettazione misurato**: ricostruzione a piani → tetto regolare per parti → tetto grezzo dalla mesh → blocco.
- **Verificare il file finale, non la geometria in memoria.** Dichiarare sempre cosa non è stato verificato.
- **Confrontare dopo ogni modifica al calcolo**: gli STL di una cattura nota devono restare identici, o la differenza va spiegata.
- Niente remesh, smoothing o decimazione dell'intera scena.

## Stato e limiti noti

- Provato su una sola cattura vera (quella con l'acquedotto) e su quattro ricavate da essa: un rettangolo piccolo (scala 1:198), un'area a U, una senza edifici in OSM, una senza acquedotto.
- Impronte di riferimento (primi 16 caratteri dello SHA-256) della cattura vera con i parametri predefiniti, uguali a quelle di prima del plugin: `tile_r1_c1` 94af02c8440c830e, `tile_r1_c2` f91dcca787d5a36b, `tile_r2_c1` ac0f9b480276963e, `tile_r2_c2` 2d2516a827716716.
- Tempi su quella cattura: circa due minuti da zero (prima più di cinque, misurati fianco a fianco), circa 20 secondi se cambiano solo incisioni, base, alberi o piatto. Oscillano molto con gli altri programmi aperti.
- Nessuno STL è stato aperto in uno slicer da questo strumento; lo fa l'utente.
- L'eseguibile è stato provato solo su questo computer (Windows 11), che ha anche Python installato: manca la prova su una macchina pulita.
- Le incisioni (0,16–0,32 mm) si vedono poco nell'anteprima.
- La finestra di scelta della cartella (tkinter, processo a parte) è verificata fino all'apertura, non con una scelta reale.
- L'eseguibile in `dist\` è precedente al plugin e a queste modifiche: va ricostruito. La costruzione è stata provata in una cartella temporanea, con riga di comando, pagina e interruzione.
- Repository git locale, senza remoto: per citarlo nella richiesta di pull ad Aleph va pubblicato. Non ci sono test: la verifica è il confronto delle impronte.
