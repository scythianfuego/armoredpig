## Custom SDR FM demodulator

### Python virtual environment

Create:

```bash
python3 -m venv .venv
```

Activate

```bash
source .venv/bin/activate
```

Install dependencies

```bash
python3 -m pip install numpy scipy soundfile
```

To deactivate the environment:

```bash
deactivate
```

### Usage

Tune BAUD_RATE first

```bash
python3 demodulator.py sdr_iq_data.wav
```
