# E28-01多功能轨道推广

Case `e28.orbit-j2`: two-body + J2 propagation from perigee over a window of fraction 0.25 around the canonical inputs. Objective: miss distance to the fixed target position `[6518616.396904396, -1809857.2825042116, -1490544.9602653016]` (m). The promotion plan screens 48 Keplerian evaluations, promotes 12 to RK4+J2 coarse, then 6 to RK4+J2 fine; the fine-only baseline draws the same number of fine evaluations (6) directly, through the same engine. Every winner below is a fine-rung observation, never a screening score.

Python 3.12.13, numpy 2.5.4, scipy 1.18.1, orbitopt from git 03732bb, seeds [0, 1], total 0 s.

## 晋升

- 种子 0:胜出者 Miss 501235.2;花 134968花 _估计; 66评价; 0.0 s.
  - `kepler-2body`:48评价,用1920的1920,最佳目标439338.6站:池已耗尽.
  - `rk4-j2-coarse`:12评价,用19872的15072,最佳目标503493.5站:池已耗尽.
  - `rk4-j2-fine`:6评价,用155616的117976,最佳目标501235.2站:池已耗尽.
- 种子 1:胜出者 Miss 948077.1;花 135688花 _估计; 66评价; 0.0 s.
  - `kepler-2body`:48评价,用1920的1920,最佳目标897056.6站:池已耗尽.
  - `rk4-j2-coarse`:12评价,用19872的15152,最佳目标951035.3站:池已耗尽.
  - `rk4-j2-fine`:6评价,用155616的118616,最佳目标948077.1站:池已耗尽.

## 纯精细

- 种子 0:胜出者 Miss 371066.5;花 109376花 _估计; 6评价; 0.0 s.
  - `rk4-j2-fine`:6评价,用155616的109376,最佳目标371066.5站:池已耗尽.
- 种子 1:胜出者 Miss 1825725.5;花 105856花 _估计; 6评价; 0.0 s.
  - `rk4-j2-fine`:6评价,用155616的105856,最佳目标1825725.5站:池已耗尽.

## 赢家比较

| 种子 | 晋升失职(m) | 纯细错失( m) |
|---|---|---|
| 0 | 501235.2 | 371066.5 |
| 1 | 948077.1 | 1825725.5 |
