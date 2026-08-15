VENV      := diar-env
ACTIVATE  := source $(VENV)/bin/activate
## Compute device: mps|cpu|auto. MPS needs macOS 14.0+ (verified on 26.6.1,
## ~5x faster than CPU, byte-identical RTTMs). Use DEVICE=auto to fall back
## to CPU automatically wherever MPS is unavailable.
DEVICE    := mps

.PHONY: setup smoke diarize eval

## Create venv and install pinned dependencies
setup:
	python3 -m venv $(VENV)
	$(ACTIVATE) && pip install --upgrade pip && pip install -r requirements.txt

## Smoke test on public audio (requires smoke_test.wav)
smoke:
	$(ACTIVATE) && python run_diarization.py smoke_test.wav --out-dir smoke_rttm --device $(DEVICE)
	$(ACTIVATE) && python evaluate_der.py --ref smoke_rttm --hyp smoke_rttm

## Diarize all audio in INPUT_DIR, write RTTMs to OUTPUT_DIR
## Usage: make diarize INPUT_DIR=path/to/audio OUTPUT_DIR=path/to/rttm
diarize:
	$(ACTIVATE) && python run_diarization.py $(INPUT_DIR)/* --out-dir $(OUTPUT_DIR) --device $(DEVICE)

## Evaluate hypothesis RTTMs against reference RTTMs
## Usage: make eval REF_DIR=path/to/ref HYP_DIR=path/to/hyp
eval:
	$(ACTIVATE) && python evaluate_der.py --ref $(REF_DIR) --hyp $(HYP_DIR)
