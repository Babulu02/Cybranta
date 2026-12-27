"""Offline honeypot command-reply router (rule table + Groq LLM fallback).

Strictly separated from the analytics evaluation in src/baselines.py, src/cascade.py,
src/novelty.py, and src/ablations.py. Never executes attacker commands on the host OS.
"""
