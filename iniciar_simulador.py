"""Inicia o simulador local. Execute: python iniciar_simulador.py"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import webbrowser


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--porta", type=int, default=8501)
    parser.add_argument("--sem-abrir", action="store_true")
    args = parser.parse_args()
    pasta = Path(__file__).resolve().parent / "simulador"
    if not (pasta / "manifesto.json").exists():
        raise SystemExit("Exporte os modelos primeiro: python src/exportar_simulador.py")
    servidor = ThreadingHTTPServer(("127.0.0.1", args.porta), partial(SimpleHTTPRequestHandler, directory=str(pasta)))
    url = f"http://127.0.0.1:{args.porta}"
    print(f"Simulador: {url}\nEncerre com Ctrl+C.", flush=True)
    if not args.sem_abrir:
        webbrowser.open(url)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        servidor.server_close()
