"""Inicia a interface local para operar o treinamento e o chat da Maria."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from genoma_llm.dashboard import main


if __name__ == "__main__":
    main()
