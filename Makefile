.PHONY: simulation rapide experience

simulation:
	python3 src/simulation.py

rapide:
	python3 src/experience.py --rapide

experience:
	python3 src/experience.py
