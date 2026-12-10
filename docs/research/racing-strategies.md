# Research: What Winning Autonomous Racers Do

Goal: learn from autonomous racing competitions and turn what winners do into a
strategy for our camera-only FPV RC mini car (single car, fixed printed track,
maximize laps in 1 minute, never cross the track's outer edges).

## 1. Competitions reviewed

| Competition | Scale / Sensors | Typical winning approach | Relevance to us |
|---|---|---|---|
| **DIY Robocars / Donkey Car** | 1:10–1:16 RC, single camera | Hand-tuned OpenCV line following + PID; NN (behavioral cloning) competitive but not clearly faster | **Very high** – closest to our setup |
| **AWS DeepRacer** | 1:18, single camera | Reinforcement learning; reward for staying near a precomputed racing line + speed | Medium – RL is heavy, overfits to one track |
| **F1TENTH / RoboRacer** | 1:10, LiDAR (+camera) | Map → minimum-curvature raceline → Pure Pursuit (or MPC) tracker | High for control ideas (Pure Pursuit, speed profile) |
| **Berkeley ROAR** | Sim + 1:10 | Outside-apex-outside cornering; LQR beat PID at high speed | Medium – cornering + controller insights |

## 2. Key findings

### 2.1 Simple, well-tuned classic vision wins small-car races
- A veteran DIY Robocars racer did very well with "essentially a glorified
  line-following robot": hand-designed OpenCV filters, finding only the center
  line, no neural network. ([a1k0n][a1k0n])
- An academic comparison found PID simpler and more efficient than neural
  networks on the tested tracks; NNs needed more processing and calibration. ([MDPI][mdpi])
- Iterating many times on parameters before race day is what student winners
  credit. ([NVIDIA][nvidia], [Lawrence][lawrence])

→ **Fits KISS**: classic CV + tuned controller first; ML only as an optional extra.

### 2.2 The racing line: outside → apex → outside
- Enter the corner wide, touch the inner point (apex), exit wide. This
  maximizes turn radius, so the car loses minimal speed. ([ROAR][roar])
- In the literature the optimal line is a trade-off between the **shortest path**
  and the **minimum-curvature path**; minimum curvature is cheap to compute and
  differs only slightly from the true time-optimal line. ([2109.05455][compdrv], [2203.03224][fg])
- Curvature = 1 / radius → tighter turn ⇒ lower max speed.

### 2.3 Pure Pursuit is the standard path tracker
- Most common racing controller because it is robust and simple: pick a
  *lookahead point* on the path ahead and steer toward it. ([survey][survey])
- **Lookahead distance is the key knob**: too short → oscillation; too long →
  corner cutting. ([adaptive PP][adapt]) Common fix: short lookahead in tight
  curves, long on straights. ([PPO-PP][ppopp])
- **Insight for us**: a long lookahead *naturally* cuts corners – we can use this
  on purpose as a cheap racing line, as long as we stay inside the outer edges.
- Camera-based 1:10 work handles steering-actuation delay and corner cutting
  explicitly (derivative term against noise). ([thesis][thesis])

### 2.4 Speed profile: slow in curves, fast on straights
- Reduce forward speed proportionally to detected curvature. ([Auriga][auriga])
- Looking far ahead lets the car brake *before* the corner, not inside it.

### 2.5 Maps are the big win – if the track is known
- The Donkey Car author: maps "will cut race times in half" – drive once,
  build a map, plot a race line. ([donkeycar][dkmap])
- DeepRacer warns that models using lots of track-specific info overfit –
  and our track "may change".

→ Our track changes *between* races but stays fixed *within* a race → "lap memory" (see §3.1).

## 3. Proposed strategy for our car

**Constraints**: the lecturer's shared car – no hardware changes (camera feed +
wheel/speed commands only, no IMU / encoders); track may change between races;
assume **no reverse**.

1. **Perception**: detect white dashed center-line segments → fit a curve
   (reference line). Also detect the outer edges (red-white curbs) as hard limits.
2. **Target path**: reference line + lateral offset toward the inside of the
   upcoming corner, offset ∝ curvature, clipped so the car stays inside the edges.
3. **Steering**: Pure Pursuit on the target path, curvature-adaptive lookahead.
4. **Speed**: `speed = v_max - k * |curvature_ahead|`, clipped to [v_min, v_max].
5. **Safety** (forward-only): state machine NORMAL → LOST (line missing: slow,
   hold last heading) → OFF-TRACK (no road: crawl forward while turning toward
   the side the road was last seen).
6. **Tuning**: in simulation first, then replay on recorded real videos, then on the car.

### 3.1 Lap memory (learn on lap 1, exploit on laps 2+)
No sensors for odometry, so no metric map. Instead, a **topological map** – the
lap as an ordered list of segments:

```
[ STRAIGHT , LEFT(sharp) , STRAIGHT(short) , RIGHT(gentle) , ... ]
```

- **Lap 1 (explore)**: drive reactively at safe speed; classify each frame's
  curvature into straight / left / right (+ sharpness); record segments.
- **Lap detection**: the checkered start/finish line on the mat (easy to detect),
  with the repeating segment sequence as a fallback.
- **Lap 2+ (exploit)**: know which segment is *next* → brake earlier, set up
  wide entry before the corner, full speed on known straights.
- **Re-sync**: every detected corner re-aligns our position in the list, so
  timing errors never accumulate. If the observed sequence stops matching the
  memory → fall back to reactive mode (safe by design).
- Stays KISS: a list + a pointer; reactive driver is always the fallback.

## 4. Open questions
- Steering/command latency of the real car (affects lookahead & speed).
- Reverse: assumed unavailable; verify later (small optional change if it exists).

## Sources
- [a1k0n]: https://www.a1k0n.net/2018/11/13/fast-line-following.html
- [mdpi]: https://www.mdpi.com/1999-4893/18/1/51/html
- [nvidia]: https://developer.nvidia.com/blog/nvidia-jetson-project-of-the-month-an-ai-powered-autonomous-miniature-race-car-gets-on-track
- [lawrence]: https://blogs.lawrence.edu/makerspace/2020/02/14/three-approaches-to-making-self-driving-rc-cars/
- [roar]: https://roar.berkeley.edu/roar-robot-open-autonomous-racing
- [compdrv]: https://arxiv.org/pdf/2109.05455
- [fg]: https://arxiv.org/html/2203.03224v5
- [survey]: https://arxiv.org/html/2506.15899v1
- [adapt]: https://arxiv.org/pdf/2111.08873
- [ppopp]: https://arxiv.org/html/2602.18386v1
- [thesis]: https://thesis.unipd.it/bitstream/20.500.12608/35586/1/Gallina_Antonio.pdf
- [auriga]: https://arxiv.org/pdf/2611.18855
- [dkmap]: https://www.donkeycar.com/updates/what-id-try-to-win-the-36-hour-self-driving-hackathon-at-aws-reinvent
- AWS DeepRacer reward examples: https://docs.aws.amazon.com/deepracer/latest/developerguide/deepracer-reward-function-examples.html
- DeepRacer multi-strategy analysis: https://aws.amazon.com/cn/blogs/china/practical-application-analysis-of-amazon-deepracer-multiple-strategy-models
- ForzaETH race stack: https://arxiv.org/pdf/2403.11784

[a1k0n]: https://www.a1k0n.net/2018/11/13/fast-line-following.html
[mdpi]: https://www.mdpi.com/1999-4893/18/1/51/html
[nvidia]: https://developer.nvidia.com/blog/nvidia-jetson-project-of-the-month-an-ai-powered-autonomous-miniature-race-car-gets-on-track
[lawrence]: https://blogs.lawrence.edu/makerspace/2020/02/14/three-approaches-to-making-self-driving-rc-cars/
[roar]: https://roar.berkeley.edu/roar-robot-open-autonomous-racing
[compdrv]: https://arxiv.org/pdf/2109.05455
[fg]: https://arxiv.org/html/2203.03224v5
[survey]: https://arxiv.org/html/2506.15899v1
[adapt]: https://arxiv.org/pdf/2111.08873
[ppopp]: https://arxiv.org/html/2602.18386v1
[thesis]: https://thesis.unipd.it/bitstream/20.500.12608/35586/1/Gallina_Antonio.pdf
[auriga]: https://arxiv.org/pdf/2611.18855
[dkmap]: https://www.donkeycar.com/updates/what-id-try-to-win-the-36-hour-self-driving-hackathon-at-aws-reinvent
