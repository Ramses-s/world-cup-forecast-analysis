# Mundial 2026 · Curazao y Costa de Marfil

[English](README.md) · **Español**

El 25 de junio, Costa de Marfil ganó 2–0. El marcador que encabeza el registro coincide con el resultado final, aunque solo concentraba el **12.73 %** de la probabilidad. La victoria de Costa de Marfil reunía un **79.20 %** sumando todos los marcadores favorables.

[Ver el análisis](world_cup_forecast.ipynb) · [Crónica de FIFA](https://www.fifa.com/en/articles/matchday-15-round-up-review-highlights)

## Qué se puede comprobar

El motor V11 calcula tasas de gol con el historial de cada selección y genera 81 marcadores mediante Poisson y Dixon–Coles. El ajuste Elo redistribuye la probabilidad entre victorias, empates y derrotas. El código original se conserva en `prediccion_maxima_v11_backtesting_auto_colab.py`.

| Resultado | Registro de Colab | Reconstrucción |
|---|---:|---:|
| Curazao | 5.60 % | 5.63 % |
| Empate | 15.20 % | 15.23 % |
| Costa de Marfil | 79.20 % | 79.13 % |
| Marcador 0–2 | 12.73 % | 12.70 % |

La última fila está incluida en la victoria visitante. La reconstrucción usa las tasas publicadas de 0.63 y 2.73 goles, ρ = −0.079, una diferencia Elo de −454.8 y un peso final de 0.38. La precisión del registro limita la comparación.

El perfil elegido acertó 72 de 120 resultados generales y colocó el marcador real entre los cinco primeros en 66 partidos. Los mismos encuentros sirvieron para elegir entre siete perfiles. El registro no acredita la hora del pronóstico.

## Ejecución local

Descomprime todos los archivos en una carpeta y ejecuta los comandos desde ahí.

```bash
python -m pip install -r requirements.txt notebook
python replay.py
python -m unittest -v
jupyter notebook world_cup_forecast.ipynb
```

## Evaluación con datos externos

`python run_match.py` ejecuta la configuración del partido de Colab en una carpeta nueva. Incluye los cuatro resultados manuales originales. Descarga el historial de [martj42](https://github.com/martj42/international_results) e intenta consultar Elo externo. Los datos cambian. Para repetir exactamente la evaluación histórica se necesitan las versiones originales. El Elo externo actual puede incorporar partidos posteriores. Los pesos 1 y 1 suman las diferencias Elo y amplifican su efecto.

Las pruebas comprueban la distribución, el marcador modal y el corte de fechas con datos sintéticos. La evaluación completa con fuentes externas queda pendiente.
