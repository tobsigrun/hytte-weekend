#!/bin/bash
cd /Users/sigurdnordbye/Desktop/NM/A-island/hytte-weekend/Astar-island
python3 main.py >> logs/round_$(date +%Y%m%d_%H%M).log 2>&1
