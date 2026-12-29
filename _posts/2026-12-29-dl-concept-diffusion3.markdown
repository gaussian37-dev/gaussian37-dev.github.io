---
layout: post
title: Diffusion 모델 (3) Flow Matching (직선 경로로 다시 학습한 영상 생성과 카메라 → 3D)
date: 2026-12-29 00:14:00
img: dl/concept/diffusion/thumbnail_3.png
categories: [dl-concept]
tags: [diffusion, flow matching, rectified flow, ddim, euler, 3d generation] # add tag
---

<br>

[deep learning 관련 글 목록](https://gaussian37.io/dl-concept-table/)

<br>

- 참조 : Score-Based Generative Modeling through Stochastic Differential Equations : https://arxiv.org/abs/2011.13456
    - 논문 설명 영상 : Score-Based Generative Modeling through Stochastic Differential Equations : https://youtu.be/xquUqSfoNJU
- 참조 : Flow Matching for Generative Modeling : https://arxiv.org/abs/2210.02747
    - 논문 설명 영상 : Flow Matching for Generative Modeling : https://youtu.be/kOC4_03z04A
- 참조 : Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow : https://arxiv.org/abs/2209.03003
- 참조 : Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (logit-normal 시간 분포) : https://arxiv.org/abs/2403.03206
- 참조 : The Cityscapes Dataset for Semantic Urban Scene Understanding : https://arxiv.org/abs/1604.01685
- 예제 그림과 3D 뷰어에 들어 있는 실제 영상, 라벨, 3D 데이터의 출처는 [Cityscapes Dataset](https://www.cityscapes-dataset.com/)이며, 비상업적인 학습 목적으로 줄이거나 변환해서 실었습니다.

<br>

- 사전 지식 : [Diffusion 모델 (1) 원리와 무조건 생성](https://gaussian37.io/dl-concept-diffusion/)
- 사전 지식 : [Diffusion 모델 (2) 조건부 생성과 classifier-free guidance](https://gaussian37.io/dl-concept-diffusion2/)

<br>

- 1편과 2편의 diffusion에는 두 가지 아쉬운 점이 남았습니다.
    - **step 수** : 예제 1에서 통과 기준을 넘은 것은 DDPM 1000 step뿐이었고, DDIM으로 step을 줄이면 품질이 크게 떨어졌습니다.
    - **3D의 사실성** : 예제 5(카메라 → 3D)는 조건 사용, 정확도, 불확실도 기준을 통과했지만, 렌더링한 영상의 KID가 0.149로 기준 0.10을 넘었고 step을 늘려도 내려가지 않았습니다.
- 이번 글에서는 데이터와 노이즈를 **직선으로 잇는** `flow matching` 을 유도하고, 예제 1과 예제 5를 데이터, 네트워크, 학습량을 그대로 둔 채 flow matching으로만 바꿔 다시 학습합니다. 결과를 먼저 말하면 두 예제 모두에서 diffusion보다 좋아졌고, 예제 5는 미리 정한 기준을 모두 통과했습니다.
- 다만 이 비교는 경로, 학습 목표, 시간 분포, 샘플러가 함께 바뀐 **방법 대 방법**의 비교입니다. 어느 요소 덕분인 지는 이 실험만으로 나눌 수 없으며, 이 점은 6장에서 다시 정리합니다.

<br>

## **목차**

<br>

- ### 읽기 전에 : 1편과 2편에서 가져오는 것
- ### 1. diffusion의 샘플링을 다시 보기
- ### 2. Flow matching 유도
- ### 3. Diffusion과의 관계
- ### 4. 예제 1 + flow matching : 노이즈 → 전방 카메라 영상
- ### 5. 예제 5 + flow matching : 전방 카메라 영상 → 3D
- ### 6. 무엇이 좋아졌고, 무엇은 아직 모르는가
- ### 7. 정리와 다음 글

<br>

## **읽기 전에 : 1편과 2편에서 가져오는 것**

<br>

- 이 글에서 계속 쓰는 기호와 용어를 모았습니다. 유도 과정은 앞의 글에 있으므로 여기서는 뜻만 적고, 자세한 설명이 있는 절을 함께 적었습니다. 링크를 누르면 해당 절로 이동합니다. 앞의 글을 읽으셨다면 건너뛰어도 됩니다.

<br>

- **diffusion을 세 문장으로 줄이면** 다음과 같습니다.
    - 진짜 데이터 $$ \mathbf{x}_0 $$ 에 노이즈를 조금씩 섞어 완전한 노이즈 $$ \mathbf{x}_T $$ 로 만드는 과정(forward)을 정해 둡니다. 배울 것이 없는 과정입니다.
    - 네트워크는 노이즈가 섞인 $$ \mathbf{x}_t $$ 를 보고 **어떤 노이즈가 섞였는지** 맞히도록 학습합니다.
    - 생성할 때는 순수한 노이즈에서 출발해, 네트워크가 맞힌 노이즈를 조금씩 걷어내며 데이터로 되돌아갑니다(reverse).

<br>

| 기호 | 뜻 | 자세한 설명 |
| --- | --- | --- |
| $$ \mathbf{x}_0 $$, $$ \boldsymbol{\epsilon} $$ | 진짜 데이터(영상 등), 표준정규분포에서 뽑은 노이즈 | [1편 6장](https://gaussian37.io/dl-concept-diffusion/#6-ddpm의-forward-process-1) |
| $$ \mathbf{x}_t $$ | 둘을 섞은 것. $$ \mathbf{x}_t = \sqrt{\bar{\alpha}_t} \, \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \, \boldsymbol{\epsilon} $$ | [1편 식 (6.2)](https://gaussian37.io/dl-concept-diffusion/#62-임의의-t로-한-번에-점프하기) |
| $$ t $$, $$ T $$ | 노이즈의 단계. $$ t = 0 $$ 이 깨끗한 데이터, $$ t = T = 1000 $$ 이 거의 순수한 노이즈 | [1편 6장](https://gaussian37.io/dl-concept-diffusion/#6-ddpm의-forward-process-1) |
| $$ \bar{\alpha}_t $$ | 남아 있는 원본의 비율을 정하는 값. $$ t $$ 가 커지면 1에서 0으로 줄어듦 | [1편 6.2절](https://gaussian37.io/dl-concept-diffusion/#62-임의의-t로-한-번에-점프하기) |
| $$ \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) $$ | 섞인 노이즈를 예측하는 네트워크 | [1편 8장](https://gaussian37.io/dl-concept-diffusion/#8-ε-prediction과-최종-loss-1) |
| $$ \hat{\mathbf{x}}_0 $$ | 예측한 노이즈를 빼서 추정한 깨끗한 데이터. 모자(^)는 "추정값" 이라는 표시 | [1편 식 (8.6)](https://gaussian37.io/dl-concept-diffusion/#84-노이즈를-맞히는-것--x를-맞히는-것) |
| $$ \mathbf{v} $$ | 노이즈 대신 예측하기도 하는 값. $$ \mathbf{v} = a_t \boldsymbol{\epsilon} - b_t \mathbf{x}_0 $$ ($$ a_t = \sqrt{\bar{\alpha}_t} $$, $$ b_t = \sqrt{1 - \bar{\alpha}_t} $$). $$ \boldsymbol{\epsilon} $$, $$ \mathbf{x}_0 $$, $$ \mathbf{v} $$ 는 하나를 알면 나머지를 계산할 수 있음 | [1편 8.5절](https://gaussian37.io/dl-concept-diffusion/#85-noise-schedule과-예측-대상--cosine-schedule-v-prediction) |
| DDPM, DDIM | 생성하는 방법. DDPM은 매 step 새 노이즈를 더하며 1000번, DDIM은 노이즈를 더하지 않고 건너뛰며 수십 번에 생성 | [1편 9장](https://gaussian37.io/dl-concept-diffusion/#9-ddpm의-샘플링과-가우시안-가정-1), [1편 10장](https://gaussian37.io/dl-concept-diffusion/#10-ddim--같은-모델-다른-샘플링-1) |
| `v_cos` | 1편에서 만든 diffusion 설정의 이름. v를 예측하고 cosine 모양으로 노이즈를 늘림 | [1편 8.5절](https://gaussian37.io/dl-concept-diffusion/#85-noise-schedule과-예측-대상--cosine-schedule-v-prediction) |
| `eps_lin` | 비교용 diffusion 설정의 이름. 노이즈를 예측하고, 매 step 섞는 양을 직선으로 늘림(DDPM 논문의 원래 설정) | [1편 8.5절](https://gaussian37.io/dl-concept-diffusion/#85-noise-schedule과-예측-대상--cosine-schedule-v-prediction) |
| CFG, $$ w $$ | 조건을 얼마나 강하게 따르게 할지 조절하는 방법과 그 세기. $$ w = 1 $$ 이면 조절하지 않은 것 | [2편 3장](https://gaussian37.io/dl-concept-diffusion2/#3-classifier-free-guidance-1) |
| regression | 노이즈 없이 정답을 바로 맞히는 보통의 학습. 답이 여러 개이면 그 평균을 냄 | [1편 1.3절](https://gaussian37.io/dl-concept-diffusion/#13-왜-regression이-아니라-생성-모델인가) |
| $$ \mathbb{E}[A \mid B] $$ | $$ B $$ 를 알 때 $$ A $$ 의 평균. 제곱 오차로 학습한 네트워크가 내는 답이 바로 이것 | [1편 식 (1.2)](https://gaussian37.io/dl-concept-diffusion/#13-왜-regression이-아니라-생성-모델인가) |

<br>

- 예제의 결과표에는 다음 지표가 나옵니다. 계산 방법은 [1편 12.2절](https://gaussian37.io/dl-concept-diffusion/#122-생성-결과를-어떻게-평가하는가)(영상)과 [1편 14.2절](https://gaussian37.io/dl-concept-diffusion/#142-3d를-어떻게-평가하는가)(3D), [2편 7.3절](https://gaussian37.io/dl-concept-diffusion2/#73-세-모델과-통과-기준)(카메라 → 3D의 기준)을 참조하세요.

<br>

| 지표 | 무엇을 재는가 | 좋은 방향 |
| --- | --- | --- |
| KID | 생성 결과 묶음과 실제 데이터 묶음이 얼마나 비슷한가. 영상을 분류 네트워크의 특징으로 바꿔 두 묶음의 분포를 비교 | 낮을수록 |
| 밝기, 디테일 비율 | 생성 영상 중 밝기와 선명한 정도가 실제 영상의 범위(5~95%) 안에 드는 비율 | 높을수록 |
| 복사율 | 학습 영상을 외워서 그대로 내놓은 것으로 의심되는 비율 | 낮을수록 |
| IoU | 생성한 3D와 정답 3D에서 물체가 있는 칸이 겹치는 비율 | 높을수록 |
| 다수결 | 같은 조건에서 8번 뽑아 절반 이상이 "있다" 고 한 칸만 남긴 결과 | - |
| 밀도 비 | 물체가 있다고 한 칸의 수를 정답의 칸 수로 나눈 값 | 1에 가까울수록 |
| Spearman | 두 값의 순서가 얼마나 같은가. 한쪽이 커질 때 다른 쪽도 항상 커지면 1 | 1에 가까울수록 |

<br>

## **1. diffusion의 샘플링을 다시 보기**

<br>

- [1편 10장](https://gaussian37.io/dl-concept-diffusion/#10-ddim--같은-모델-다른-샘플링-1)의 DDIM($$ \eta = 0 $$)은 같은 $$ \mathbf{x}_T $$ 에서 항상 같은 결과를 내는 결정론적 샘플러였습니다. 결정론적으로 노이즈를 데이터로 옮긴다는 것은, 노이즈 공간의 점이 데이터 공간의 점으로 이어지는 **경로**가 정해져 있다는 뜻이고, 이 경로는 상미분방정식(ODE)으로 쓸 수 있습니다.
- `ODE` 는 어렵게 들리지만 **"지금 위치와 시각을 알면 어느 방향으로 얼마나 빨리 움직일지 정해져 있다"** 는 규칙입니다. 강물에 띄운 나뭇잎을 생각하면 됩니다. 물의 속도가 위치와 시각마다 정해져 있으면, 나뭇잎을 놓은 곳만으로 어디에 도착할지 정해집니다. 반대로 매 step 새 노이즈를 더하는 DDPM은 바람에 흔들리는 나뭇잎이라서 같은 곳에 놓아도 매번 다른 곳에 도착합니다.

<br>

#### **DDIM이 ODE라는 것을 식으로 확인하기**

<br>

- **먼저 보면 좋은 곳** : DDIM의 식이 어떻게 나왔는지는 [1편 10.2절](https://gaussian37.io/dl-concept-diffusion/#102-marginal을-유지하는-역방향-분포-설계)과 [1편 10.3절](https://gaussian37.io/dl-concept-diffusion/#103-σₜ를-고르는-방법--η)
- [1편 식 (10.2)](https://gaussian37.io/dl-concept-diffusion/#102-marginal을-유지하는-역방향-분포-설계)에서 $$ \sigma_t = 0 $$ 으로 두고, $$ \hat{\mathbf{x}}_0 $$ 자리에 [1편 식 (8.6)](https://gaussian37.io/dl-concept-diffusion/#84-노이즈를-맞히는-것--x를-맞히는-것)을 넣은 다음 양변을 $$ \sqrt{\bar{\alpha}_{t-1}} $$ 로 나눕니다.

<br>

- $$ \frac{\mathbf{x}_{t-1}}{\sqrt{\bar{\alpha}_{t-1}}} = \frac{\mathbf{x}_t}{\sqrt{\bar{\alpha}_t}} + \left( \sqrt{\frac{1 - \bar{\alpha}_{t-1}}{\bar{\alpha}_{t-1}}} - \sqrt{\frac{1 - \bar{\alpha}_t}{\bar{\alpha}_t}} \right) \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) $$

<br>

- 같은 모양이 반복되므로 이름을 붙입니다. $$ \bar{\mathbf{x}} = \mathbf{x}_t / \sqrt{\bar{\alpha}_t} $$ 는 신호의 크기가 1이 되도록 늘린 값이고, $$ \lambda = \sqrt{(1 - \bar{\alpha}_t) / \bar{\alpha}_t} $$ 는 신호에 비해 노이즈가 몇 배인지를 나타냅니다. $$ \mathbf{x}_t = \sqrt{\bar{\alpha}_t} \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon} $$ 를 $$ \sqrt{\bar{\alpha}_t} $$ 로 나누면 $$ \bar{\mathbf{x}} = \mathbf{x}_0 + \lambda \boldsymbol{\epsilon} $$ 이라는 간단한 뜻이 됩니다. 위 식은 다음과 같이 짧아집니다.

<br>

- $$ \bar{\mathbf{x}}_{\text{다음}} - \bar{\mathbf{x}}_{\text{지금}} = (\lambda_{\text{다음}} - \lambda_{\text{지금}}) \, \boldsymbol{\epsilon}_\theta \quad \xrightarrow{\text{간격을 줄이면}} \quad \frac{d \bar{\mathbf{x}}}{d \lambda} = \boldsymbol{\epsilon}_\theta $$

<br>

- "움직인 거리 = 시간 간격 × 속도" 의 모양입니다. **DDIM은 노이즈의 비율 $$ \lambda $$ 를 시간으로 삼고, 예측한 노이즈를 속도로 삼아 움직이는 ODE를 띄엄띄엄 계산한 것**입니다.
- DDPM처럼 노이즈를 더하는 과정도 step을 무한히 잘게 나누면 확률미분방정식(SDE)이 되고, 그 SDE와 **매 시각의 분포가 똑같은 ODE**가 항상 있다는 것이 알려져 있습니다(`probability flow ODE`). 아래 영상의 논문이 이 관점을 정리한 것이고, DDIM의 ODE가 여기에 해당합니다.

<br>

- 논문 설명 영상 : Score-Based Generative Modeling through Stochastic Differential Equations

<br>
<center><iframe src="https://www.youtube.com/embed/xquUqSfoNJU" title="Score-Based Generative Modeling through Stochastic Differential Equations" width="800" height="450" style="border:0; max-width:100%;" allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen loading="lazy"></iframe></center>
<br>

- 이제 step 수의 문제를 다시 볼 수 있습니다. step을 적게 쓰면 한 번에 멀리 가야 하므로, **속도가 도중에 많이 바뀔수록** "출발할 때의 속도로 끝까지 간다" 고 계산한 한 step의 오차가 커집니다. [1편 11장](https://gaussian37.io/dl-concept-diffusion/#11-2d-점-분포로-보는-ddpm과-ddim-1)의 2D 점 실험에서 DDIM 경로가 곡선을 그리는 것을 봤고, 예제 1에서 10~20 step으로 줄였을 때 영상이 뭉개지는 것도 이 오차와 관련이 있습니다.
- 그렇다면 처음부터 **경로가 곧도록** 설계하면 어떨까요? 이것이 flow matching(그 중에서도 `rectified flow`)의 출발점입니다. 먼저 이 생각을 따라 식을 유도하고, 정말 경로를 곧게 한 덕분에 좋아지는지는 3.1절에서 따로 확인합니다.

<br>

## **2. Flow matching 유도**

<br>

- 논문 설명 영상 : Flow Matching for Generative Modeling

<br>
<center><iframe src="https://www.youtube.com/embed/kOC4_03z04A" title="Flow Matching for Generative Modeling" width="800" height="450" style="border:0; max-width:100%;" allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen loading="lazy"></iframe></center>
<br>

### **2.1. 경로 정의**

<br>

- 시간 $$ s \in [0, 1] $$ 에서 $$ s = 0 $$ 을 데이터, $$ s = 1 $$ 을 노이즈로 둡니다(1편의 $$ t = 0 $$ 이 데이터, $$ t = T $$ 가 노이즈인 것과 같은 방향). 데이터 $$ \mathbf{x}_0 \sim p_{\text{data}} $$ 와 노이즈 $$ \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 를 하나씩 뽑아 **직선으로** 잇습니다.

<br>

- $$ \mathbf{x}_s = (1 - s) \, \mathbf{x}_0 + s \, \boldsymbol{\epsilon} \tag{2.1} $$

<br>

- 이 직선 위를 움직이는 점의 속도는 $$ s $$ 와 무관한 상수입니다.

<br>

- $$ \frac{d\mathbf{x}_s}{ds} = \boldsymbol{\epsilon} - \mathbf{x}_0 \tag{2.2} $$

<br>

- [1편 식 (6.2)](https://gaussian37.io/dl-concept-diffusion/#62-임의의-t로-한-번에-점프하기)의 $$ \mathbf{x}_t = \sqrt{\bar{\alpha}_t} \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon} $$ 와 비교하면, 두 계수가 $$ (\sqrt{\bar{\alpha}_t}, \sqrt{1 - \bar{\alpha}_t}) $$ 에서 $$ (1 - s, s) $$ 로 바뀌었을 뿐입니다. 1편의 계수는 제곱의 합이 1이 되도록(분산 유지) 정해서 $$ (\mathbf{x}_0, \boldsymbol{\epsilon}) $$ 평면에서 원호를 따라 움직이고, flow matching은 직선을 따라 움직입니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/fm/fm_forward.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 같은 영상에 두 방식으로 노이즈를 섞은 모습입니다. 윗줄은 1편의 cosine schedule(원호), 아랫줄은 flow matching(직선)이며, 각 그림 위에 $$ \mathbf{x}_0 $$ 와 $$ \boldsymbol{\epsilon} $$ 의 계수를 적었습니다. 원호는 두 계수의 제곱의 합이 항상 1이지만, 직선은 두 계수의 합이 1입니다. 그래서 직선 경로의 중간에서는 섞인 값의 분산이 1보다 작아집니다(두 성분의 분산이 1이라면 $$ (1 - s)^2 + s^2 $$, $$ s = 0.5 $$ 에서 0.5).

<br>

### **2.2. 한 점의 속도에서 전체의 속도로**

<br>

- 식 (2.2)는 **$$ \mathbf{x}_0 $$ 와 $$ \boldsymbol{\epsilon} $$ 을 모두 알 때**의 속도입니다. 생성할 때는 지금 위치 $$ \mathbf{x}_s $$ 만 알고, 이 점이 어느 $$ (\mathbf{x}_0, \boldsymbol{\epsilon}) $$ 쌍에서 왔는 지는 모릅니다. 같은 위치 $$ \mathbf{x} $$ 를 지나는 직선은 여러 개이므로, 위치마다 그 직선들의 속도를 평균 낸 **속도장**을 생각합니다.

<br>

- $$ \mathbf{u}_s(\mathbf{x}) = \mathbb{E} \left[ \boldsymbol{\epsilon} - \mathbf{x}_0 \mid \mathbf{x}_s = \mathbf{x} \right] \tag{2.3} $$

<br>

- **숫자 예** : 데이터가 $$ -1 $$ 과 $$ 1 $$ 두 개뿐이고 반반이라고 하겠습니다. 시각 $$ s = 0.5 $$ 에 위치 $$ x = 0.3 $$ 에 있다면, $$ 0.3 = 0.5 \, x_0 + 0.5 \, \epsilon $$ 이므로 가능한 쌍은 둘입니다.

<br>

| 데이터 $$ x_0 $$ | 그때의 노이즈 $$ \epsilon $$ | 속도 $$ \epsilon - x_0 $$ | 이 쌍일 확률 |
| --- | --- | --- | --- |
| $$ 1 $$ | $$ -0.4 $$ | $$ -1.4 $$ | 0.77 |
| $$ -1 $$ | $$ 1.6 $$ | $$ 2.6 $$ | 0.23 |

<br>

- $$ \epsilon = 1.6 $$ 은 표준정규분포에서 $$ -0.4 $$ 보다 드문 값이라서 둘째 쌍의 확률이 작습니다. 평균 속도는 $$ 0.77 \times (-1.4) + 0.23 \times 2.6 \approx -0.47 $$ 입니다. 생성할 때는 $$ s $$ 가 줄어드는 방향으로 가므로 부호가 반대가 되어, 이 점은 더 그럴듯한 $$ 1 $$ 쪽으로 움직입니다.
- 이제 모든 점이 각자의 직선을 따라가는 대신 이 평균 속도를 따라 움직인다고 하겠습니다.

<br>

- $$ \frac{d\mathbf{x}}{ds} = \mathbf{u}_s(\mathbf{x}) \tag{2.4} $$

<br>

- 점 하나하나가 가는 길은 원래의 직선과 달라집니다. 그런데도 **매 시각 전체 분포는 원래와 똑같습니다.** 그래서 $$ s = 1 $$ 에서 $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 로 출발한 점들을 식 (2.4)로 $$ s = 0 $$ 까지 옮기면 그 분포가 $$ p_{\text{data}} $$ 가 됩니다. flow matching이 성립하는 이유가 되는 가장 중요한 성질이므로 증명해 보겠습니다.

<br>

#### **증명 : 평균 속도로 움직여도 분포는 같다**

<br>

- **아이디어** : 분포를 직접 다루는 대신, 분포를 "재는 자" 를 하나 정합니다. 임의의 부드러운 함수 $$ \varphi(\mathbf{x}) $$ 를 골라 그 평균 $$ \mathbb{E}[\varphi(\mathbf{x}_s)] $$ 를 봅니다. $$ \varphi(x) = x $$ 이면 평균을, $$ \varphi(x) = x^2 $$ 이면 퍼진 정도를 재는 식입니다. **어떤 $$ \varphi $$ 로 재도 값이 같다면 두 분포는 같습니다.**
- **1단계 : 직선을 따라 움직일 때.** $$ \mathbf{x}_s = (1 - s) \mathbf{x}_0 + s \boldsymbol{\epsilon} $$ 의 속도는 $$ \boldsymbol{\epsilon} - \mathbf{x}_0 $$ 이므로, 합성함수의 미분(chain rule)으로 다음을 얻습니다.

<br>

- $$ \begin{aligned} \frac{d}{ds} \mathbb{E} \left[ \varphi(\mathbf{x}_s) \right] & = \mathbb{E} \left[ \nabla \varphi(\mathbf{x}_s)^{\top} (\boldsymbol{\epsilon} - \mathbf{x}_0) \right] \\ & = \mathbb{E}_{\mathbf{x}_s} \left[ \nabla \varphi(\mathbf{x}_s)^{\top} \, \mathbb{E} \left[ \boldsymbol{\epsilon} - \mathbf{x}_0 \mid \mathbf{x}_s \right] \right] = \mathbb{E}_{\mathbf{x}_s} \left[ \nabla \varphi(\mathbf{x}_s)^{\top} \, \mathbf{u}_s(\mathbf{x}_s) \right] \end{aligned} $$

<br>

- 둘째 줄이 핵심입니다. 전체 평균은 "$$ \mathbf{x}_s $$ 가 같은 것끼리 먼저 평균 내고, 그 결과를 다시 평균 낸 것" 과 같습니다. 반 평균을 인원수로 다시 평균 내면 학교 평균이 되는 것과 같은 이치입니다. $$ \mathbf{x}_s $$ 가 같은 것끼리는 $$ \nabla \varphi(\mathbf{x}_s) $$ 도 같으므로 밖으로 나오고, 안에는 식 (2.3)의 평균 속도만 남습니다.
- **2단계 : 평균 속도를 따라 움직일 때.** 식 (2.4)를 따르는 점을 $$ \mathbf{y}_s $$ 라고 하면 속도가 $$ \mathbf{u}_s(\mathbf{y}_s) $$ 이므로 chain rule로 바로 나옵니다.

<br>

- $$ \frac{d}{ds} \mathbb{E} \left[ \varphi(\mathbf{y}_s) \right] = \mathbb{E}_{\mathbf{y}_s} \left[ \nabla \varphi(\mathbf{y}_s)^{\top} \, \mathbf{u}_s(\mathbf{y}_s) \right] $$

<br>

- **3단계 : 비교.** 두 식은 완전히 같은 모양입니다. 지금 분포만 알면 다음 순간의 분포가 어떻게 바뀌는지를 정해 주는 **같은 규칙**이고, 출발하는 분포도 $$ s = 1 $$ 에서 $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 로 같습니다. 같은 곳에서 출발해 같은 규칙으로 변하므로 $$ \mathbf{x}_s $$ 와 $$ \mathbf{y}_s $$ 의 분포는 모든 시각에 같습니다. (속도장이 충분히 매끄러우면 이 규칙의 답이 하나뿐이라는 수학적 사실을 사용했습니다.) $$ \blacksquare $$
- 이 규칙을 확률밀도 $$ p_s $$ 로 쓴 것이 `continuity equation` $$ \partial p_s / \partial s = - \nabla \cdot (p_s \mathbf{u}_s) $$ 입니다. "어떤 칸의 양이 변한 만큼 옆 칸에서 들어오거나 나갔다" 는, 물의 양이 보존된다는 뜻의 식입니다. 논문에서는 보통 이 식으로 증명합니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/fm/fm_velocity_toy.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- $$ -1 $$ 과 $$ 1 $$ 근처에 모인 데이터로 확인한 그림입니다. 왼쪽은 학습할 때 쓰는 직선으로, 무작위로 짝지었기 때문에 서로 엇갈립니다. 가운데는 평균 속도를 따라간 길로, **엇갈리지 않습니다.** 한 위치의 속도는 하나뿐이므로 두 길이 만나면 그 뒤로는 같은 길이 되어야 하기 때문입니다. 길의 모양은 다르지만 분포는 같습니다. $$ s = 0.5 $$ 에서 점 40만 개의 5%, 25%, 75%, 95% 위치를 재면 직선 쪽은 $$ -1.16, -0.53, 0.53, 1.16 $$, 평균 속도 쪽은 $$ -1.16, -0.53, 0.52, 1.16 $$ 입니다. 오른쪽 그림은 3.1절에서 설명합니다.
- 여기서 주의할 점은 **개별 직선은 곧지만 식 (2.4)의 경로가 곧은 것은 아니라는** 점입니다. 직선이 엇갈리는 곳에서는 속도를 평균 내므로 가운데 그림처럼 경로가 휘어집니다.

<br>

### **2.3. 학습 : 조건부 속도를 맞히면 된다**

<br>

- **먼저 보면 좋은 곳** : 제곱 오차로 학습하면 평균을 배우는 이유는 [1편 1.3절](https://gaussian37.io/dl-concept-diffusion/#13-왜-regression이-아니라-생성-모델인가)
- 네트워크 $$ \mathbf{u}_\theta(\mathbf{x}_s, s) $$ 로 식 (2.3)을 근사하고 싶습니다. 그대로 쓰면 loss는 다음과 같지만,

<br>

- $$ L_{\text{FM}}(\theta) = \mathbb{E}_{s, \, \mathbf{x}_s} \left[ \lVert \mathbf{u}_\theta(\mathbf{x}_s, s) - \mathbf{u}_s(\mathbf{x}_s) \rVert^2 \right] \tag{2.5} $$

<br>

- 정답 $$ \mathbf{u}_s(\mathbf{x}_s) $$ 는 조건부 기댓값이라 계산할 수 없습니다. 대신 **한 쌍의 속도** $$ \boldsymbol{\epsilon} - \mathbf{x}_0 $$ 를 정답으로 씁니다.

<br>

- $$ L_{\text{CFM}}(\theta) = \mathbb{E}_{s, \, \mathbf{x}_0, \, \boldsymbol{\epsilon}} \left[ \lVert \mathbf{u}_\theta(\mathbf{x}_s, s) - (\boldsymbol{\epsilon} - \mathbf{x}_0) \rVert^2 \right] \tag{2.6} $$

<br>

- 두 loss의 gradient가 같다는 것을 보이겠습니다. 두 식을 전개하면 $$ \lVert \mathbf{u}_\theta \rVert^2 $$ 항은 같고, $$ \theta $$ 와 무관한 정답의 제곱 항은 gradient에 영향이 없습니다. 남는 것은 교차항인데, $$ \mathbf{x}_s $$ 로 먼저 조건을 걸어 기댓값을 나누면

<br>

- $$ \begin{aligned} \mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}} \left[ \mathbf{u}_\theta(\mathbf{x}_s, s)^{\top}(\boldsymbol{\epsilon} - \mathbf{x}_0) \right] & = \mathbb{E}_{\mathbf{x}_s} \left[ \mathbf{u}_\theta(\mathbf{x}_s, s)^{\top} \, \mathbb{E} \left[ \boldsymbol{\epsilon} - \mathbf{x}_0 \mid \mathbf{x}_s \right] \right] \\ & = \mathbb{E}_{\mathbf{x}_s} \left[ \mathbf{u}_\theta(\mathbf{x}_s, s)^{\top} \, \mathbf{u}_s(\mathbf{x}_s) \right] \end{aligned} \tag{2.7} $$

<br>

- 이 되어 두 loss의 교차항도 같습니다. 따라서 $$ L_{\text{CFM}} = L_{\text{FM}} + \text{const} $$ 이고, 계산할 수 있는 식 (2.6)을 최소화하면 됩니다. 상수는 $$ \mathbb{E} \lVert (\boldsymbol{\epsilon} - \mathbf{x}_0) - \mathbf{u}_s(\mathbf{x}_s) \rVert^2 $$, 즉 같은 위치를 지나는 직선들의 속도가 평균에서 흩어진 정도입니다. 그래서 **완벽하게 학습해도 loss는 0이 되지 않습니다.** 앞의 숫자 예라면 속도가 $$ -1.4 $$ 또는 $$ 2.6 $$ 인데 답은 $$ -0.47 $$ 하나만 낼 수 있으므로 오차가 남습니다.
- 이 논리는 [1편 식 (1.2)](https://gaussian37.io/dl-concept-diffusion/#13-왜-regression이-아니라-생성-모델인가)와 같습니다. L2 loss로 회귀하면 최적해는 조건부 평균이 되므로, **한 쌍의 속도를 맞히도록 학습하면 네트워크는 자동으로 평균 속도 $$ \mathbf{u}_s $$ 를 배웁니다.** 1편에서 정답을 아는 역방향 분포 $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) $$ 에 맞추어 학습했던 것과 같은 구조입니다.

<br>

- 학습 코드는 1편의 DDPM보다 짧습니다.

<br>

```python
for x0 in loader:
    eps = torch.randn_like(x0)
    s = torch.sigmoid(torch.randn(x0.shape[0]))               # 3.3절의 logit-normal 시간 분포
    sv = s.view(-1, 1, 1, 1)
    xs = (1 - sv) * x0 + sv * eps                             # 식 (2.1)
    loss = ((model(xs, s * 1000) - (eps - x0)) ** 2).mean()   # 식 (2.6). 시간은 1편과 같은 embedding 에 넣기 위해 x1000
    opt.zero_grad(); loss.backward(); opt.step()
```

<br>

### **2.4. 샘플링 : Euler 적분**

<br>

- 생성은 $$ s = 1 $$ 의 노이즈에서 $$ s = 0 $$ 까지 식 (2.4)를 적분하는 것입니다. 가장 단순한 Euler 방법을 씁니다. 0과 1 사이를 $$ N $$ 개 구간으로 나누고 $$ s_k > s_{k+1} $$ 이면,

<br>

- $$ \mathbf{x}_{s_{k+1}} = \mathbf{x}_{s_k} + (s_{k+1} - s_k) \, \mathbf{u}_\theta(\mathbf{x}_{s_k}, s_k) \tag{2.8} $$

<br>

- 이 방법의 오차가 어디에서 오는지 보겠습니다. 실제 경로를 $$ s $$ 에서 $$ h $$ 만큼 움직인 곳을 테일러 전개로 쓰면 다음과 같습니다.

<br>

- $$ \mathbf{x}(s + h) = \underbrace{\mathbf{x}(s) + h \, \frac{d \mathbf{x}}{ds}}_{\text{Euler가 계산하는 값}} + \underbrace{\frac{h^2}{2} \, \frac{d^2 \mathbf{x}}{ds^2} + \cdots}_{\text{버린 값}} $$

<br>

- 버린 값에는 **속도가 변하는 정도** $$ d^2 \mathbf{x} / ds^2 $$ 가 곱해져 있습니다. 속도가 일정한 직선 경로라면 0이므로 $$ N = 1 $$ 로도 정확하고, 경로가 휠수록 오차가 커집니다. step을 $$ N $$ 개로 나누면 한 step의 오차는 $$ h^2 = 1/N^2 $$ 에 비례하고 그것이 $$ N $$ 번 쌓이므로, 전체 오차는 대략 $$ 1/N $$ 에 비례합니다. 위 그림의 오른쪽에서 step이 10, 20, 50일 때 오차가 0.048, 0.024, 0.010으로 이 비율을 따릅니다.
- **1 step이면 어떻게 될까요?** $$ s = 1 $$ 에서는 $$ \mathbf{x}_1 = \boldsymbol{\epsilon} $$ 이라 데이터에 대한 정보가 전혀 없습니다. 그래서 $$ \mathbf{u}_1(\boldsymbol{\epsilon}) = \boldsymbol{\epsilon} - \mathbb{E}[\mathbf{x}_0] $$ 이고, 한 번에 가면 $$ \boldsymbol{\epsilon} - \mathbf{u}_1 = \mathbb{E}[\mathbf{x}_0] $$, 즉 어떤 노이즈에서 출발해도 **데이터 전체의 평균**에 도착합니다. 앞의 예에서는 모든 점이 $$ -1 $$ 도 $$ 1 $$ 도 아닌 0으로 갑니다. 적은 step의 결과가 뭉개져 보이는 이유이고, 4편에서 다룰 MeanFlow가 풀려는 문제입니다.
- 식 (2.1)에서 $$ \mathbf{x}_0 $$ 와 $$ \boldsymbol{\epsilon} $$ 도 되돌릴 수 있습니다. $$ \mathbf{x}_s - s(\boldsymbol{\epsilon} - \mathbf{x}_0) = \mathbf{x}_0 $$ 이므로,

<br>

- $$ \hat{\mathbf{x}}_0 = \mathbf{x}_s - s \, \hat{\mathbf{u}}, \qquad \hat{\boldsymbol{\epsilon}} = \mathbf{x}_s + (1 - s) \, \hat{\mathbf{u}} \tag{2.9} $$

<br>

- 이 글의 예제에서는 1편의 DDIM과 같게, 매 step $$ \hat{\mathbf{x}}_0 $$ 를 데이터 범위 $$ [-1, 1] $$ 로 자른 뒤 속도를 다시 계산해서 씁니다. 2편의 CFG([2편 식 (3.4)](https://gaussian37.io/dl-concept-diffusion2/#32-likelihood-항만-키우기))도 출력 $$ \hat{\mathbf{u}} $$ 에 그대로 적용합니다.

<br>

```python
@torch.no_grad()
def euler_sample(model, xT, steps):
    ss = torch.linspace(1.0, 0.0, steps + 1).tolist()
    x = xT
    for s, s_next in zip(ss[:-1], ss[1:]):
        u = model(x, torch.full((len(x),), s * 1000))
        x0 = (x - s * u).clamp(-1, 1)                          # 식 (2.9)
        u = (x - x0) / s                                       # 자른 x0 와 맞는 속도
        x = x + (s_next - s) * u                               # 식 (2.8)
    return x
```

<br>

## **3. Diffusion과의 관계**

<br>

### **3.1. 같은 가족, 다른 선택**

<br>

- **먼저 보면 좋은 곳** : SNR과 v-prediction, 가중치의 비교는 [1편 8.5절](https://gaussian37.io/dl-concept-diffusion/#85-noise-schedule과-예측-대상--cosine-schedule-v-prediction)
- 식 (2.1)과 [1편 식 (6.2)](https://gaussian37.io/dl-concept-diffusion/#62-임의의-t로-한-번에-점프하기)는 모두 $$ \mathbf{x} = a \, \mathbf{x}_0 + b \, \boldsymbol{\epsilon} $$ 꼴의 가우시안 경로입니다. 그래서 $$ \mathbf{x}_s $$ 와 $$ \hat{\mathbf{u}} $$ 를 알면 식 (2.9)로 $$ \hat{\mathbf{x}}_0 $$, $$ \hat{\boldsymbol{\epsilon}} $$ 을 구할 수 있고, 거기서 [1편 식 (8.8)](https://gaussian37.io/dl-concept-diffusion/#85-noise-schedule과-예측-대상--cosine-schedule-v-prediction)의 $$ \hat{\mathbf{v}} $$ 도 만들 수 있습니다. **네트워크가 무엇을 예측하든 서로 변환되는 같은 정보**입니다.
- 샘플러도 같은 가족입니다. 식 (2.8)에 $$ \hat{\mathbf{u}} = \hat{\boldsymbol{\epsilon}} - \hat{\mathbf{x}}_0 $$ 와 $$ \mathbf{x}_{s_k} = (1 - s_k) \hat{\mathbf{x}}_0 + s_k \hat{\boldsymbol{\epsilon}} $$ 를 넣어 정리해 보겠습니다.

<br>

- $$ \mathbf{x}_{s_{k+1}} = (1 - s_k) \hat{\mathbf{x}}_0 + s_k \hat{\boldsymbol{\epsilon}} + (s_{k+1} - s_k)(\hat{\boldsymbol{\epsilon}} - \hat{\mathbf{x}}_0) = (1 - s_{k+1}) \, \hat{\mathbf{x}}_0 + s_{k+1} \, \hat{\boldsymbol{\epsilon}} $$

<br>

- "추정한 데이터와 노이즈를 **다음 시각의 비율로 다시 섞는다**" 는 뜻입니다. 1편의 DDIM $$ \mathbf{x}_{t-1} = \sqrt{\bar{\alpha}_{t-1}} \, \hat{\mathbf{x}}_0 + \sqrt{1 - \bar{\alpha}_{t-1}} \, \hat{\boldsymbol{\epsilon}} $$ 과 완전히 같고, 섞는 비율만 다릅니다.

<br>

#### **경로가 곧으면 정말 더 좋은가**

<br>

- 그렇다면 네트워크가 완벽할 때 두 방법의 결과는 얼마나 다를까요? 1장에서처럼 신호의 크기로 나눈 값으로 비교합니다. flow matching에서는 $$ \bar{\mathbf{x}} = \mathbf{x}_s / (1 - s) = \mathbf{x}_0 + \lambda \boldsymbol{\epsilon} $$, $$ \lambda = s / (1 - s) $$ 입니다. $$ s $$ 로 미분하고 식 (2.4)와 식 (2.9)를 넣습니다.

<br>

- $$ \frac{d \bar{\mathbf{x}}}{ds} = \frac{\mathbf{u}_s}{1 - s} + \frac{\mathbf{x}_s}{(1 - s)^2} = \frac{\mathbf{x}_s + (1 - s) \, \mathbf{u}_s}{(1 - s)^2} = \frac{\hat{\boldsymbol{\epsilon}}}{(1 - s)^2}, \qquad \frac{d \lambda}{ds} = \frac{1}{(1 - s)^2} \quad \Rightarrow \quad \frac{d \bar{\mathbf{x}}}{d \lambda} = \hat{\boldsymbol{\epsilon}} $$

<br>

- **1장에서 얻은 DDIM의 ODE와 똑같은 식입니다.** 직선 경로와 원호 경로는 같은 길을 다른 배율로 본 것이고, 네트워크가 완벽하다면 같은 노이즈에서 출발해 **정확히 같은 데이터에 도착**합니다. 앞의 1차원 예에서 두 방법을 2만 step으로 잘게 계산하면 도착점의 차이가 평균 0.00001도 되지 않습니다.
- step을 줄였을 때도 차이가 크지 않았습니다. 2.2절 그림의 오른쪽이 그 결과입니다.

<br>

| step 수 | 1 | 2 | 5 | 10 | 20 | 50 |
| --- | --- | --- | --- | --- | --- | --- |
| 직선 경로 (Euler) | 1.00 | 0.45 | 0.093 | 0.048 | 0.024 | 0.010 |
| 원호 경로 (cosine, DDIM) | 1.00 | 0.45 | 0.083 | 0.040 | 0.021 | 0.009 |

<br>

- 정확한 도착점과의 평균 차이입니다. 두 방법의 오차는 거의 같고, 이 예에서는 오히려 원호 쪽이 조금 작습니다. 따라서 **"경로가 직선이라서 적은 step으로 된다" 는 설명만으로는 부족합니다.** 다만 이것은 정답 속도를 정확히 아는 1차원 예이고, 실제로는 네트워크가 속도를 배워야 하므로 **무엇을 어떤 비중으로 배우는지**가 결과를 바꿀 수 있습니다. 3.2절과 3.3절이 그 차이입니다.

<br>

- 노이즈의 양도 비교해 보겠습니다. 1편에서 $$ \mathrm{SNR} $$ 은 신호와 노이즈의 분산의 비, 즉 $$ \mathbf{x}_0 $$ 의 계수의 제곱을 $$ \boldsymbol{\epsilon} $$ 의 계수의 제곱으로 나눈 값이었습니다. flow matching은 계수가 $$ (1 - s, s) $$ 이므로 바로 나옵니다. 1편의 cosine schedule에서 offset $$ s = 0.008 $$ 을 무시하면 $$ \sqrt{\bar{\alpha}} \approx \cos(\pi \tau/2) $$ ($$ \tau = t/T $$) 입니다.

<br>

- $$ \text{cosine : } \mathrm{SNR}(\tau) \approx \cot^2 \left( \frac{\pi \tau}{2} \right), \qquad \text{flow matching : } \mathrm{SNR}(s) = \left( \frac{1-s}{s} \right)^2 \tag{3.1} $$

<br>

- 두 곡선은 모두 시간의 중간에서 SNR = 1을 지나고 양 끝에서 0과 무한대로 가는, 꽤 닮은 모양입니다. 같은 SNR의 두 입력은 크기만 다를 뿐 같은 정보를 담고 있습니다. 따라서 flow matching의 이득은 "노이즈를 더 잘 섞어서" 라기보다 아래의 **설계 선택들**에서 온다고 보는 것이 맞습니다.

<br>

### **3.2. 무엇이 달라지는가**

<br>

| 요소 | diffusion (`v_cos`, 1~2편) | flow matching (`fm_rf`, 이 글) |
| --- | --- | --- |
| 경로 | 분산 유지 원호 | 직선 |
| 네트워크 출력 | $$ \mathbf{v} = a_t \boldsymbol{\epsilon} - b_t \mathbf{x}_0 $$ | $$ \mathbf{u} = \boldsymbol{\epsilon} - \mathbf{x}_0 $$ |
| 학습 시간 분포 | $$ t \sim \mathrm{Uniform} \{1, \ldots, 1000\} $$ | $$ s = \mathrm{sigmoid}(n), \; n \sim \mathcal{N}(0, 1) $$ (logit-normal) |
| 끝점 | $$ t = T $$ 에서도 신호가 미세하게 남음 | $$ s = 1 $$ 에서 정확히 순수한 노이즈 |
| 샘플러 | DDPM 1000 (확률적) 또는 DDIM (결정론적) | Euler (결정론적) |

<br>

- 네트워크 출력의 차이는 [1편 8.5절](https://gaussian37.io/dl-concept-diffusion/#85-noise-schedule과-예측-대상--cosine-schedule-v-prediction)과 같은 방식으로 **$$ s $$ 별 loss 가중치의 차이**로 바꿔 볼 수 있습니다. 같은 $$ \mathbf{x}_s $$ 에서 식 (2.9)를 쓰면 $$ \mathbf{x}_0 - \hat{\mathbf{x}}_0 = -s(\mathbf{u} - \hat{\mathbf{u}}) $$ 이므로 $$ \lVert \mathbf{u} - \hat{\mathbf{u}} \rVert^2 = \lVert \mathbf{x}_0 - \hat{\mathbf{x}}_0 \rVert^2/s^2 $$ 입니다. $$ \sqrt{\mathrm{SNR}} = (1 - s)/s $$ 이므로 $$ 1/s = 1 + \sqrt{\mathrm{SNR}} $$ 이고, [1편 식 (8.10)](https://gaussian37.io/dl-concept-diffusion/#85-noise-schedule과-예측-대상--cosine-schedule-v-prediction)의 v-prediction과 같은 기준으로 비교할 수 있습니다.

<br>

- $$ \lVert \mathbf{v} - \hat{\mathbf{v}} \rVert^2 = (1 + \mathrm{SNR}) \, \lVert \mathbf{x}_0 - \hat{\mathbf{x}}_0 \rVert^2, \qquad \lVert \mathbf{u} - \hat{\mathbf{u}} \rVert^2 = \left( 1 + \sqrt{\mathrm{SNR}} \right)^2 \lVert \mathbf{x}_0 - \hat{\mathbf{x}}_0 \rVert^2 $$

<br>

| SNR | v-prediction의 가중치 | flow matching의 가중치 | 비 |
| --- | --- | --- | --- |
| 0.01 (거의 노이즈) | 1.01 | 1.21 | 1.2배 |
| 1 (반반) | 2 | 4 | **2배** |
| 100 (거의 깨끗함) | 101 | 121 | 1.2배 |

<br>

- 양 끝에서는 두 방법의 비가 1.2배인데 중간에서는 2배입니다. 즉 flow matching은 **노이즈와 신호가 비슷한 중간 구간**을 상대적으로 더 중요하게 봅니다. 다음 절의 시간 분포도 같은 방향입니다.

<br>

### **3.3. logit-normal 시간 분포**

<br>

- 1편의 diffusion은 $$ t $$ 를 균일하게 뽑았습니다. 그런데 노이즈가 거의 없는 쪽($$ \mathbf{x}_0 $$ 가 거의 보임)과 거의 노이즈뿐인 쪽($$ \hat{\mathbf{x}}_0 $$ 가 평균 장면에 가까움)은 모두 비교적 쉬운 문제이고, 무엇을 만들 지가 정해지는 것은 중간 구간입니다. logit-normal 분포는 표준 정규 분포에서 뽑은 $$ n $$ 을 sigmoid에 통과시켜 $$ s $$ 를 만듭니다.
- $$ s $$ 의 밀도는 변수를 바꿔서 구합니다. $$ s = \mathrm{sigmoid}(n) $$ 을 거꾸로 풀면 $$ n = \log \frac{s}{1 - s} $$ 이고, 이것을 미분하면 $$ \frac{dn}{ds} = \frac{1}{s} + \frac{1}{1 - s} = \frac{1}{s (1 - s)} $$ 입니다. 확률은 구간을 바꿔 불러도 같아야 하므로 $$ p(s) \, ds = p(n) \, dn $$ 이고, $$ p(s) = p(n) \, \frac{dn}{ds} $$ 에 표준정규분포의 식을 넣으면 됩니다.

<br>

- $$ p(s) = \frac{1}{\sqrt{2 \pi} \, s(1 - s)} \exp \left( -\frac{1}{2} \left( \log \frac{s}{1-s} \right)^2 \right) \tag{3.2} $$

<br>

- 이 분포는 $$ s = 0.5 $$ 근처에 몰려 있고 양 끝으로 갈수록 작아집니다. 같은 학습량 중 더 많은 부분을 중간 구간에 쓰게 됩니다. $$ 0.25 < s < 0.75 $$ 인 표본이 균일하게 뽑으면 50%인데 여기서는 73%이고, 양 끝($$ s < 0.1 $$ 또는 $$ s > 0.9 $$)은 20%에서 3%로 줄어듭니다. 대규모 rectified flow 모델(Stable Diffusion 3)에서 여러 시간 분포를 비교해 좋은 결과를 보인 선택이며, 이 글은 그 기본값($$ \mathcal{N}(0, 1) $$)을 그대로 썼습니다.

<br>

### **3.4. 이 비교로 말할 수 있는 것**

<br>

- 3.2절 표의 다섯 요소가 함께 바뀌므로, 아래 실험은 **"이 글의 diffusion 설정" 과 "이 글의 flow matching 설정" 의 비교**입니다. 결과가 좋아졌을 때 그것이 직선 경로 때문인지, 학습 시간 분포 때문인지, 샘플러 때문인지는 나눌 수 없습니다. 데이터, 네트워크 구조, 학습 iteration, batch, EMA, 평가 방법은 모두 같습니다.

<br>

## **4. 예제 1 + flow matching : 노이즈 → 전방 카메라 영상**

<br>

- [1편 예제 1](https://gaussian37.io/dl-concept-diffusion/#12-예제-1--노이즈--전방-카메라-영상-1)과 같은 데이터(Cityscapes $$ 64 \times 128 $$, 도시가 겹치지 않는 학습 22,973 / 검증 500 / 테스트 500), 같은 U-Net(17.2M), 같은 60,000 iteration과 batch 128로 flow matching을 학습했습니다. 검증 KID(Euler 50 step)가 가장 낮은 55,000 iteration의 EMA 가중치를 씁니다.
- 통과 기준은 1편 예제 1과 같고(KID ≤ 0.10, 밝기와 디테일 범위 안 비율 ≥ 0.8, 복사율 ≤ 0.15), 학습 전에 세 가지 가설을 적어 두었습니다.

<br>

| 가설 | 내용 | 결과 |
| --- | --- | --- |
| H1 | Euler 1000 step이 1편과 같은 기준을 모두 통과한다 | 맞음 |
| H2 | 10, 20 step에서 diffusion(`v_cos`, DDIM)보다 KID가 표준오차의 2배 이상 낮다 | 맞음 |
| H3 | Euler 50 step이 KID 기준을 통과한다 | 맞음 |

<br>

### **4.1. 결과**

<br>

| step | flow matching (Euler) | diffusion `v_cos` | diffusion `eps_lin` | 장당 시간 |
| --- | --- | --- | --- | --- |
| 1000 | **0.055 ± 0.004** | 0.080 ± 0.007 (DDPM) | 0.079 ± 0.007 (DDPM) | 0.37 s |
| 100 | **0.067 ± 0.004** | 0.107 ± 0.008 (DDIM) | 0.206 ± 0.015 (DDIM) | 0.038 s |
| 50 | **0.090 ± 0.006** | 0.134 ± 0.009 (DDIM) | 0.309 ± 0.018 (DDIM) | 0.019 s |
| 20 | 0.139 ± 0.007 | 0.205 ± 0.010 (DDIM) | 0.568 ± 0.025 (DDIM) | 0.008 s |
| 10 | 0.214 ± 0.009 | 0.305 ± 0.010 (DDIM) | 0.965 ± 0.031 (DDIM) | 0.004 s |

<br>

- 표의 값은 테스트 500장의 KID이며, 굵은 값은 네 기준을 모두 통과한 경우입니다. 이 표의 ± 는 대략적인 표준오차로, 1편 표의 ±(100장 부분집합 사이의 표준편차)와는 다른 값입니다.
- **flow matching은 Euler 50 step부터 통과했고, diffusion은 1000 step에서만 통과했습니다.** 같은 품질 기준에 약 20배 적은 네트워크 호출로 도달한 것입니다. 한 번의 호출 비용은 같으므로 장당 시간도 그만큼 줄어듭니다.
- 같은 step 수에서는 모든 구간에서 flow matching의 KID가 가장 낮고, 1000 step에서도 0.055로 diffusion의 0.080보다 낮습니다.
- 10, 20 step은 flow matching도 기준에 못 미칩니다. 디테일 범위 안 비율이 각각 0.28, 0.60으로, step이 너무 적으면 여전히 뭉개집니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/fm/fm_steps_kid.png" alt="Drawing" style="width: 800px;"/></center>
<br>

<br>
<center><img src="../assets/img/dl/concept/diffusion/fm/fm_vs_diffusion_grid.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 같은 시작 노이즈에서 diffusion(DDIM)과 flow matching(Euler)을 50, 20, 10 step으로 비교한 그림입니다. 두 샘플러 모두 결정론적이라 **같은 노이즈에서 거의 같은 장면**이 나오고, flow matching 쪽이 더 또렷합니다. 서로 다른 방법으로 학습했는데도 장면이 비슷한 것은 우연이 아닙니다. 3.1절에서 본 것처럼 두 방법의 ODE가 같아서, 두 네트워크가 완벽하다면 같은 노이즈에서 똑같은 장면이 나와야 하기 때문입니다. 남은 차이는 학습 오차와 step 오차입니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/fm/fm_samples_euler50.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- Euler 50 step으로 만든 고정 seed의 앞 16장입니다(고르지 않았습니다).

<br>
<center><img src="../assets/img/dl/concept/diffusion/fm/fm_reverse.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 생성 과정의 $$ \mathbf{x}_s $$ 와 $$ \hat{\mathbf{x}}_0 $$ 입니다. diffusion과 마찬가지로 평균 장면에서 출발해 큰 배치, 물체, 세부 순서로 정해집니다.
- 이 결과는 $$ 64 \times 128 $$, 하나의 데이터셋, 한 번의 학습에서 얻은 것입니다.

<br>

## **5. 예제 5 + flow matching : 전방 카메라 영상 → 3D**

<br>

- [2편 예제 5](https://gaussian37.io/dl-concept-diffusion2/#7-예제-5--전방-카메라-영상--3d-컬러-볼륨-1)의 v2와 **모든 것이 같고 학습 목표와 샘플러만 다른** 모델(`fm_rf`)입니다. 같은 조건 네트워크(영상 특징을 캘리브레이션으로 3D 격자에 올리고 모든 block에 더함), 같은 U-Net, 같은 120,000 iteration, 같은 CFG 학습(10% 조건 지움)을 썼고, regression의 조건 encoder에서 시작한 것도 같습니다. 통과 기준과 $$ w $$ 를 고르는 규칙(검증 IoU 최대)도 같습니다.
- 2편의 C3 사실성 기준은 "1000 step으로 만든 3D의 front render KID" 이므로, flow matching은 Euler 1000 step으로 평가했습니다.

<br>

### **5.1. 결과 : 모든 기준 통과**

<br>

| 기준 | `fm_rf` | `v_cos` (2편) | 기준값 |
| --- | --- | --- | --- |
| C1 조건 사용 | 7.20 | 7.15 | $$ \geq 1.5 $$ |
| C2 정확도 (다수결 IoU / regression IoU) | 1.11 | 1.06 | $$ \geq 0.9 $$ |
| C3 사실성 (KID front, 1000 step) | **0.080** | 0.149 | $$ \leq 0.10 $$, regression(0.296)보다 낮을 것 |
| C4 불확실도 (Spearman) | 1.00 | 1.00 | $$ \geq 0.8 $$ |
| 판정 | **통과** | C3만 미달 |  |

<br>

- **flow matching은 네 기준을 모두 통과했습니다.** 이 시리즈에서 3D를 생성하는 모델이 미리 정한 기준을 모두 넘은 것은 이것이 처음입니다. diffusion이 넘지 못한 사실성 기준을 KID 0.149 → 0.080으로 넘었고, 나머지 세 기준도 diffusion과 같거나 조금 낫습니다.

<br>

| 모델 | IoU 표본 1개 | IoU 다수결 | 색 오차 (0~255) | 밀도 비 | KID front |
| --- | --- | --- | --- | --- | --- |
| regression | 0.134 | - | 11.0 | 0.87 | 0.296 |
| diffusion `v_cos` | 0.122 | 0.142 | 12.2 | 1.09 | 0.149 |
| flow matching `fm_rf` | **0.129** | **0.149** | **10.5** | 1.11 | **0.080** |

<br>

- 색 오차도 세 모델 중 가장 작습니다. regression은 평균을 내서 색이 회색에 가까워지고, diffusion은 물체 표면에 다른 색이 섞였던 것과 비교됩니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex5/ex5_fm_front.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 테스트 장면 앞에서부터 6개입니다. 왼쪽부터 입력 영상, 정답, regression, diffusion 표본 1개, flow matching 표본 3개입니다. diffusion에서 보였던 물체 표면의 색 얼룩과 가장 가까운 지면의 색 띠가 flow matching에서는 거의 사라지고, 첫 장면의 노란 차, 셋째 장면의 빨간 차처럼 영상의 색이 3D에 더 잘 옮겨집니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex5/ex5_fm_chase.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex5/ex5_one_case.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 한 장면을 세 시점(차량 카메라 위치, 차량 뒤 위, 위)에서 본 것입니다. 위에서 보면 차이가 가장 분명합니다. regression은 횡단보도와 차선이 광선 방향으로 길게 번져 있고, flow matching의 두 표본은 횡단보도의 줄무늬와 왼쪽의 빨간 차를 정답과 비슷한 위치에 놓습니다. 두 표본은 먼 곳의 물체 배치가 서로 조금씩 다릅니다.

<br>

### **5.2. step 수와 guidance**

<br>

| step | `fm_rf` KID front | `fm_rf` IoU 표본 1개 | `v_cos` KID front | `v_cos` IoU 표본 1개 | 장면당 시간 |
| --- | --- | --- | --- | --- | --- |
| 1000 | 0.080 | 0.128 | 0.149 (DDPM) | 0.116 | 약 1.06 s |
| 100 | 0.075 | 0.128 | 0.200 (DDIM) | 0.122 | 약 0.11 s |
| 50 | 0.072 | 0.129 | 0.200 (DDIM) | 0.122 | 약 0.056 s |
| 20 | 0.067 | 0.130 | 0.205 (DDIM) | 0.124 | 약 0.025 s |
| 10 | 0.071 | 0.132 | 0.224 (DDIM) | 0.128 | 약 0.014 s |

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex5/ex5_steps.png" alt="Drawing" style="width: 900px;"/></center>
<br>

- flow matching은 **10 step까지 줄여도 KID가 0.10 아래**입니다(0.071). diffusion은 1000 step에서도 0.149였으므로, flow matching의 10 step이 diffusion의 어떤 step 수보다도 사실적인 3D를 만듭니다. 장면 하나에 약 0.014초입니다.
- 예제 1에서는 step을 줄이면 flow matching도 품질이 떨어졌는데, 예제 5에서는 거의 떨어지지 않습니다. 조건(영상)이 장면의 대부분을 정해 주므로 posterior가 좁고, 따라서 노이즈에서 데이터로 가는 경로도 덜 복잡하기 때문으로 보입니다. 이 해석은 측정으로 확인한 것은 아닙니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex5/ex5_guidance.png" alt="Drawing" style="width: 900px;"/></center>
<br>

| $$ w $$ | `fm_rf` IoU 표본 1개 | `fm_rf` KID front | `v_cos` IoU 표본 1개 | `v_cos` KID front |
| --- | --- | --- | --- | --- |
| 1 | 0.118 | 0.111 | 0.110 | 0.218 |
| 1.5 | 0.124 | 0.092 | 0.118 | 0.201 |
| 2 | 0.127 | 0.078 | 0.121 | 0.194 |
| 3 (선택) | 0.129 | 0.072 | 0.122 | 0.200 |

<br>

- 테스트 장면, 50 step 기준입니다. 두 모델 모두 검증 IoU 규칙으로 $$ w = 3 $$ 이 선택되었습니다.
- flow matching은 $$ w $$ 를 키울수록 IoU와 KID가 **함께** 좋아집니다. [2편 예제 4](https://gaussian37.io/dl-concept-diffusion2/#6-예제-4--segmentation-map--전방-카메라-영상-1)에서는 $$ w > 1 $$ 에서 사실성이 나빠졌던 것과 다른 결과입니다. 이 예제에서 guidance가 없으면($$ w = 1 $$) KID 0.111로 기준을 넘지 못하므로, CFG가 통과에 필요했다는 점도 기록해 둡니다.

<br>

### **5.3. 거리별 정확도와 불확실도**

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex5/ex5_iou_by_distance.png" alt="Drawing" style="width: 900px;"/></center>
<br>

| 거리 | regression | `v_cos` 다수결 | `fm_rf` 표본 1개 | `fm_rf` 다수결 |
| --- | --- | --- | --- | --- |
| 8~12 m | 0.312 | 0.315 | 0.294 | **0.333** |
| 12~16 m | 0.206 | 0.205 | 0.199 | **0.223** |
| 16~20 m | 0.140 | 0.152 | 0.141 | **0.156** |
| 20~30 m | 0.064 | 0.085 | 0.076 | **0.085** |

<br>

- flow matching의 다수결은 **모든 거리에서 regression보다 정확**합니다(8~12 m +7%, 12~16 m +8%, 16~20 m +12%, 20~30 m +34%). diffusion의 다수결은 12~16 m에서 regression과 같은 수준이었는데, flow matching은 가까운 곳에서도 앞섭니다.

<br>

| 불일치 수준 | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| `fm_rf` 다수결 오차율 | 0.008 | 0.136 | 0.248 | 0.370 | 0.726 |
| `v_cos` 다수결 오차율 (2편) | 0.008 | 0.140 | 0.266 | 0.386 | 0.728 |

<br>

- 표본 간 불일치가 오차를 예측하는 성질은 flow matching에서도 그대로입니다(Spearman 1.00).

<br>

### **5.4. 3D로 직접 보기**

<br>

- 2편과 같은 뷰어입니다. `flow matching 샘플 1~3` 을 골라 정답, regression, diffusion과 비교해 보시기 바랍니다. 마우스 왼쪽 버튼으로 회전, 휠로 확대, 오른쪽 버튼으로 이동합니다.

<br>
<center><iframe src="../assets/img/dl/concept/diffusion/viewer/ex5_viewer.html" width="100%" height="560" style="border:0;" loading="lazy"></iframe></center>
<br>

- [뷰어를 새 창에서 열기](../assets/img/dl/concept/diffusion/viewer/ex5_viewer.html)

<br>

## **6. 무엇이 좋아졌고, 무엇은 아직 모르는가**

<br>

- 같은 데이터, 같은 네트워크, 같은 학습량에서 diffusion을 flow matching으로 바꾼 결과를 정리합니다.

<br>

|  | 예제 1 (영상) | 예제 5 (카메라 → 3D) |
| --- | --- | --- |
| 통과에 필요한 step | diffusion 1000 → flow matching **50** | diffusion 통과 못함 → flow matching **10 step부터** 통과 |
| 1000 step KID | 0.080 → **0.055** | 0.149 → **0.080** |
| 조건 일치 / 정확도 | - | 다수결 IoU 0.142 → **0.149**, 모든 거리에서 regression 이상 |
| 불확실도 | - | 둘 다 Spearman 1.00 |

<br>

- **확인된 것** : 이 글의 설정에서 flow matching은 두 예제 모두 diffusion보다 사실적인 결과를 더 적은 step으로 만들었고, 예제 5에서는 diffusion이 넘지 못한 기준을 넘었습니다.
- **아직 모르는 것** : 3.2절의 다섯 요소 중 무엇이 이 차이를 만들었는 지입니다. 몇 가지 단서는 있습니다.
    - 예제 5의 diffusion은 1000 step까지 늘려도 KID가 0.149 아래로 내려가지 않았습니다. 샘플러의 적분 오차가 원인이라면 step을 늘릴수록 좋아져야 하므로, 차이의 상당 부분은 샘플러보다 **학습된 모델 자체**에 있을 가능성이 큽니다.
    - 3.1절에서 본 것처럼 네트워크가 완벽하다면 경로의 모양은 도착점을 바꾸지 않습니다. 그렇다면 남는 유력한 후보는 **네트워크가 무엇을 얼마나 연습했는가**, 즉 학습 시간 분포(logit-normal)와 출력의 형태에 따른 가중치입니다. 둘 다 중간 구간을 더 많이 연습하게 만듭니다. 이를 가르려면 "diffusion + logit-normal 시간 분포" 처럼 요소를 하나씩 바꾼 학습이 필요하며, 이 글에서는 하지 않았습니다.
- 따라서 "flow matching이 diffusion보다 본질적으로 우월하다" 가 아니라, **"이 글의 문제와 설정에서는 flow matching의 기본 설계가 diffusion의 기본 설계보다 좋은 결과를 냈다"** 가 정확한 결론입니다.

<br>

## **7. 정리와 다음 글**

<br>

- 이론 부분을 한 줄씩 정리합니다.
    - flow matching은 데이터와 노이즈를 직선으로 잇고, 그 직선의 속도 $$ \boldsymbol{\epsilon} - \mathbf{x}_0 $$ 를 L2로 회귀합니다. L2 회귀의 최적해가 조건부 평균이므로 네트워크는 위치마다의 평균 속도를 배웁니다.
    - 생성은 그 속도장을 따라 노이즈에서 데이터로 ODE를 적분하는 것이고, 속도가 덜 변할수록 적은 step으로 정확합니다. 평균 속도로 움직여도 매 시각의 분포가 같으므로 노이즈에서 출발해 데이터 분포에 도착합니다.
    - diffusion과는 같은 가우시안 경로 가족이며, 차이는 경로의 모양, 학습 시간 분포, 출력 형태(가중치), 샘플러에 있습니다. 네트워크가 완벽하다면 같은 노이즈에서 같은 데이터에 도착하므로, 실제 차이는 주로 학습 방식에서 나온다고 볼 수 있습니다.

<br>

- 이 시리즈의 이론은 diffusion 계열의 생성이 MapTR 같은 vectorized HD map 생성에도 거의 그대로 대응됩니다. 관련 논문을 읽을 때 아래 대응표를 가지고 보시면 좋습니다.

<br>

| 이 시리즈의 개념 | 영상 / 3D 생성 | Vectorized map 생성 |
| --- | --- | --- |
| $$ \mathbf{x}_0 $$ | 영상, 3D 볼륨 (또는 그 latent) | map element들의 polyline 점 좌표 집합 |
| forward process | 픽셀, voxel에 노이즈 추가 | 점 좌표(정규화된 BEV 좌표)에 노이즈 추가 |
| denoising 네트워크 | U-Net | MapTR 계열의 transformer decoder (노이즈에서 시작한 query를 반복해서 정제) |
| 조건 $$ \mathbf{c} $$ 와 넣는 방식 | segmentation(concat), 카메라 특징(3D 격자로 올려 모든 block에 더함) | 카메라 BEV feature (cross-attention) |
| 여러 표본의 차이 | 예제 5의 표본 간 불일치 = 오차 예측 | 맵의 불확실성 (표본들을 BEV grid에 rasterize 한 뒤 셀 별 분산) |

<br>

- [1편 11장](https://gaussian37.io/dl-concept-diffusion/#11-2d-점-분포로-보는-ddpm과-ddim-1)의 2D 점 실험은 둘째 열을 점 하나 수준으로 줄인 실험이고, 예제 5의 불확실도 분석은 마지막 행의 "표본 간 차이 = 불확실성" 을 3D에서 수치로 확인한 것입니다.

<br>

- 다음 글(4편, 준비 중)에서는 마지막 예제인 **360° 멀티 카메라 → 3D 장면**(예제 6)과, 같은 문제를 1~2 step으로 생성하는 **MeanFlow** 를 다룰 예정입니다. 예제 5에서 남은 두 한계, 즉 전방 한 대의 좁은 시야와 낮은 해상도를 넘는 것이 목표입니다.
    - **조건** : 카메라 6대의 영상과 캘리브레이션, 그리고 인지 결과(3D 박스, HD map). 학습할 때는 정답 레이아웃에 잡음을 섞어 주고, 평가할 때는 실제 인지 모델의 출력을 넣어 학습과 평가의 조건이 다를 때 무슨 일이 생기는 지도 봅니다.
    - **정답** : 여러 프레임의 LiDAR를 모아 만든 360° 3D
    - **방법** : [2편 4장](https://gaussian37.io/dl-concept-diffusion2/#4-latent-diffusion과-clip--stable-diffusion의-구조-1)의 latent 방식. 3D 오토인코더로 압축한 공간에서 flow matching으로 생성합니다.

<br>

[deep learning 관련 글 목록](https://gaussian37.io/dl-concept-table/)

<br>
