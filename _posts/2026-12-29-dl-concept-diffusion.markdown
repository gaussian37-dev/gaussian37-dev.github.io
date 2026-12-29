---
layout: post
title: Diffusion 모델 (1) 원리와 무조건 생성 (VAE에서 DDPM, DDIM까지, 영상 · BEV · 3D 예제)
date: 2026-12-29 00:12:00
img: dl/concept/diffusion/thumbnail_1.png
categories: [dl-concept]
tags: [diffusion, ddpm, ddim, vae, elbo, v-prediction, cosine schedule, kid] # add tag
---

<br>

[deep learning 관련 글 목록](https://gaussian37.io/dl-concept-table/)

<br>

- 참조 : Auto-Encoding Variational Bayes (VAE) : https://arxiv.org/abs/1312.6114
    - 논문 설명 영상 : Auto-Encoding Variational Bayes : https://youtu.be/3ksG4gsQiSw
- 참조 : The continuous Bernoulli: fixing a pervasive error in variational autoencoders : https://arxiv.org/abs/1907.06845
- 참조 : Denoising Diffusion Probabilistic Models (DDPM) : https://arxiv.org/abs/2006.11239
    - 논문 설명 영상 : Denoising Diffusion Probabilistic Models : https://youtu.be/G1HByXLoZ0g
- 참조 : Denoising Diffusion Implicit Models (DDIM) : https://arxiv.org/abs/2010.02502
    - 논문 설명 영상 : Denoising Diffusion Implicit Models : https://youtu.be/0J-woAnfJ5Y
- 참조 : Improved Denoising Diffusion Probabilistic Models (cosine schedule) : https://arxiv.org/abs/2102.09672
    - 논문 설명 영상 : Improved Denoising Diffusion Probabilistic Models : https://youtu.be/VhgztpfAZbQ
- 참조 : Progressive Distillation for Fast Sampling of Diffusion Models (v-prediction) : https://arxiv.org/abs/2202.00512
    - 논문 설명 영상 : Progressive Distillation for Fast Sampling of Diffusion Models : https://youtu.be/9BFz9GzcEiM
- 참조 : Demystifying MMD GANs (KID) : https://arxiv.org/abs/1801.01401
- 참조 : The Cityscapes Dataset for Semantic Urban Scene Understanding : https://arxiv.org/abs/1604.01685
- 예제 그림과 3D 뷰어에 들어 있는 실제 영상, 라벨, 3D 데이터의 출처는 [Cityscapes Dataset](https://www.cityscapes-dataset.com/)이며, 비상업적인 학습 목적으로 줄이거나 변환해서 실었습니다.
- 참조 : https://lilianweng.github.io/posts/2021-07-11-diffusion-models/

<br>

- 사전 지식 : [ML(Maximum Likelihood)와 MAP(maximum a posterior)](https://gaussian37.io/ml-concept-mle%20and%20map/)
- 사전 지식 : [AutoEncoder의 모든것 (2) : Manifold Learning](https://gaussian37.io/dl-concept-autoencoder2/)
- 사전 지식 : [VAE(Variational AutoEncoder)](https://gaussian37.io/dl-concept-vae/)
- 사전 지식 : [IPM(Inverse Perspective Mapping)을 이용한 BEV(Bird Eye View) 변환](https://gaussian37.io/vision-concept-ipm/)

<br>

- 이 시리즈는 **카메라 영상을 보고 주변의 3D 장면을 그려 내는 생성 모델**을 이해하는 것을 목표로 `Diffusion` 을 처음부터 쌓아 올립니다. 전체 구성은 다음과 같습니다.
    - **1편 (이 글)** : diffusion의 원리를 `MLE` → `VAE` → `DDPM` → `DDIM` 순서로 유도하고, 조건 없이 노이즈에서 영상, BEV, 3D 볼륨을 생성하는 예제 1~3을 다룹니다.
    - **[2편](https://gaussian37.io/dl-concept-diffusion2/)** : 조건을 넣는 방법과 `classifier-free guidance` 를 다루고, segmentation → 영상(예제 4), 카메라 영상 → 3D(예제 5)를 학습합니다.
    - **[3편](https://gaussian37.io/dl-concept-diffusion3/)** : `flow matching` 을 유도하고 예제 1과 예제 5를 같은 조건에서 다시 학습하여 diffusion과 비교합니다.
    - **4편 (준비 중)** : 카메라 6대 → 360° 3D(예제 6)와, 1~2 step으로 생성하는 `MeanFlow` 를 다룹니다.
- 수식은 가능한 한 생략 없이 전개하되, 각 단계마다 **왜 이렇게 전개하는 지**를 먼저 설명하겠습니다.
- 예제는 모두 [Cityscapes](https://www.cityscapes-dataset.com/) 데이터로 직접 학습한 결과입니다. 각 예제의 **통과 기준은 학습 전에 정해 두었고**, 기준을 통과하지 못한 결과도 그대로 싣습니다.

<br>

## **목차**

<br>

- ### 1. 왜 노이즈에서 시작하는가 : prior와 posterior
- ### 2. 이 글의 표기법
- ### 3. MLE 관점으로 다시 보는 딥러닝
- ### 4. 이미지 생성이란 무엇인가 : manifold와 AutoEncoder
- ### 5. VAE : latent variable과 ELBO
- ### 6. DDPM의 forward process
- ### 7. DDPM의 ELBO 전개
- ### 8. ε-prediction과 최종 Loss
- ### 9. DDPM의 샘플링과 가우시안 가정
- ### 10. DDIM : 같은 모델, 다른 샘플링
- ### 11. 2D 점 분포로 보는 DDPM과 DDIM
- ### 12. 예제 1 : 노이즈 → 전방 카메라 영상
- ### 13. 예제 2 : 노이즈 → IPM BEV 영상
- ### 14. 예제 3 : 3D 노이즈 → 3D 컬러 볼륨
- ### 15. 정리
- ### 16. 부록 : 헷갈리기 쉬운 표기와 사실 관계

<br>

## **1. 왜 노이즈에서 시작하는가 : prior와 posterior**

<br>

- 이 시리즈의 앞쪽 예제들은 모두 **노이즈에서 이미지를 만드는 것**으로 시작합니다. 처음 보면 이상하게 느껴질 수 있습니다. 자율주행에서 필요한 것은 **카메라가 지금 본 장면**을 그려 주는 것이지, 아무 도로나 그럴듯하게 그려 주는 것이 아니기 때문입니다.
- 실제로 쓰이는 diffusion 모델은 대부분 관측(카메라 영상, 텍스트, 지도 등)을 입력으로 받습니다. 이 절에서는 먼저 그 이유를 정리하고, 그럼에도 노이즈에서 시작하는 생성부터 공부하는 이유를 설명하겠습니다.

<br>

### **1.1. 두 종류의 생성**

<br>

- 생성 모델이 표본을 뽑는 방법은 크게 두 가지입니다.
    - `무조건 생성 (unconditional)` : $$ \mathbf{x} \sim p_{\text{data}}(\mathbf{x}) $$. 입력 없이 "도로 장면은 대체로 이렇게 생겼다"는 분포에서 하나를 뽑습니다.
    - `조건부 생성 (conditional)` : $$ \mathbf{x} \sim p_{\text{data}}(\mathbf{x} \mid \mathbf{c}) $$. 관측 $$ \mathbf{c} $$ 가 주어졌을 때 **그 관측과 모순되지 않는 장면들**의 분포에서 하나를 뽑습니다.
- 두 분포는 베이즈 정리로 연결됩니다.

<br>

- $$ p(\mathbf{x} \mid \mathbf{c}) = \frac{p(\mathbf{c} \mid \mathbf{x}) \, p(\mathbf{x})}{p(\mathbf{c})} \tag{1.1} $$

<br>

- 각 항의 역할은 다음과 같습니다.
    - $$ p(\mathbf{x}) $$ : 관측을 보기 전, 장면에 대해 가지고 있는 믿음입니다. `prior`
    - $$ p(\mathbf{c} \mid \mathbf{x}) $$ : 장면이 $$ \mathbf{x} $$ 라면 관측 $$ \mathbf{c} $$ 가 나올 가능성입니다. `likelihood`. 관측을 고정하고 장면의 함수로 읽으므로 장면에 대한 확률분포가 아닙니다(3.1절).
    - $$ p(\mathbf{x} \mid \mathbf{c}) $$ : 관측을 반영한 뒤의 믿음입니다. `posterior`
- [MLE와 MAP 글](https://gaussian37.io/ml-concept-mle%20and%20map/)에서는 모델 파라미터에 대한 prior와 posterior를 다뤘습니다. 여기서는 같은 구조를 **장면 자체**에 적용한다고 보시면 됩니다.

<br>

- 용어가 겹치는 부분을 미리 구분하겠습니다. 이 글에서 `prior` 라는 말은 두 군데에서 나옵니다.
    - 1장의 prior $$ p_{\text{data}}(\mathbf{x}) $$ 는 **장면에 대한 믿음**입니다.
    - 6장 이후의 $$ p(\mathbf{x}_T) = \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 는 **샘플링을 시작하는 노이즈 분포**입니다. VAE의 $$ p(\mathbf{z}) $$ 와 같은 역할입니다.
- 마찬가지로 7장의 $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) $$ 도 posterior라고 부르지만, 이것은 노이즈를 더하는 과정의 역방향 분포이고 1장의 장면 posterior와는 다른 대상입니다.

<br>

### **1.2. 실제로는 posterior를 쓴다**

<br>

- 널리 쓰이는 diffusion 응용을 조건 $$ \mathbf{c} $$ 기준으로 나열하면 다음과 같습니다.

<br>

| 응용 | 조건 $$ \mathbf{c} $$ | 생성 결과 $$ \mathbf{x} $$ |
| --- | --- | --- |
| Text-to-image | 문장 | 영상 |
| 초해상도 | 저해상도 영상 | 고해상도 영상 |
| Inpainting | 일부가 가려진 영상 | 가려진 부분이 채워진 영상 |
| 레이아웃 기반 생성 | segmentation, edge, depth map | 영상 |
| 주행 영상 생성 (world model) | 이전 프레임, 주행 경로, BEV 레이아웃 | 다음 프레임들 |
| 카메라 기반 3D 장면 생성 | 카메라 영상 | 3D 장면 |

<br>

- 이 응용들의 공통점은 **관측만으로는 정답이 하나로 정해지지 않는다**는 것입니다.
    - 카메라 한 대는 깊이를 직접 재지 못합니다. 같은 영상을 만드는 3D 장면이 여러 개입니다.
    - 차 뒤에 가려진 곳은 영상에 아예 없습니다.
    - 멀리 있는 물체는 픽셀 몇 개로만 보입니다.
    - segmentation map은 "여기에 차가 있다"까지만 알려 주고, 차의 색이나 차종은 알려 주지 않습니다.
- 그래서 출력은 값 하나가 아니라 **분포**, 즉 posterior $$ p(\mathbf{x} \mid \mathbf{c}) $$ 가 됩니다.

<br>

### **1.3. 왜 regression이 아니라 생성 모델인가**

<br>

- 관측 $$ \mathbf{c} $$ 에서 장면 $$ \mathbf{x} $$ 를 바로 예측하는 네트워크 $$ f $$ 를 L2 loss로 학습한다고 해 보겠습니다. 이 문제의 최적해는 조건부 평균입니다.

<br>

- $$ f^{*}(\mathbf{c}) = \arg \min_{f} \; \mathbb{E} \left[ \lVert \mathbf{x} - f(\mathbf{c}) \rVert^2 \right] = \mathbb{E} \left[ \mathbf{x} \mid \mathbf{c} \right] \tag{1.2} $$

<br>

- 가능한 답이 하나라면 평균이 곧 정답이므로 문제가 없습니다. 하지만 가능한 답이 여러 개라면 평균은 **어느 답과도 닮지 않은 흐릿한 결과**가 됩니다.
    - 예를 들어 먼 곳의 차가 왼쪽 차선에 있을 수도, 오른쪽 차선에 있을 수도 있다면, 평균은 두 차선에 반투명한 차가 반씩 걸쳐 있는 모습입니다.
    - 이것은 학습이 부족해서 생기는 문제가 아닙니다. 식 (1.2)의 정답 자체가 평균이기 때문입니다.
- 생성 모델은 평균을 내지 않고 posterior에서 **표본을 하나씩 뽑습니다**.
    - 표본 하나하나는 선명하고 관측과 모순되지 않습니다.
    - 같은 관측으로 여러 번 뽑았을 때 **표본끼리 달라지는 부분**이 곧 관측이 정해 주지 못한 부분, 즉 불확실도입니다.
- 사람이 보는 실시간 3D 시각화처럼 "선명하면서도 관측과 맞는 장면"이 필요한 곳에서 생성 모델을 쓰는 이유가 여기에 있습니다.

<br>

### **1.4. 그런데 왜 노이즈에서 시작하는 예제부터 보는가**

<br>

- 결국 쓰는 것이 posterior라면 처음부터 조건부 예제를 보면 될 것 같지만, 무조건 생성부터 보는 데에는 네 가지 이유가 있습니다.

<br>

- **① 조건부 diffusion은 무조건 diffusion에 입력 하나를 더한 것입니다.** 노이즈를 더하는 과정, 학습 loss, 샘플링 알고리즘이 모두 그대로이고, 네트워크 입력에 $$ \mathbf{c} $$ 가 추가될 뿐입니다. 8장에서 유도할 loss와 비교해 보면 차이가 $$ \mathbf{c} $$ 하나뿐인 것을 볼 수 있습니다.

<br>

- $$ L_{\text{cond}} = \mathbb{E}_{t, \; (\mathbf{x}_0, \mathbf{c}) \sim p_{\text{data}}, \; \boldsymbol{\epsilon}} \left[ \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta \left( \sqrt{\bar{\alpha}_t} \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon}, \, t, \, \mathbf{c} \right) \right\|^2 \right] \tag{1.3} $$

<br>

- 원리는 $$ \mathbf{c} $$ 가 없는 상태에서 이해하는 것이 훨씬 쉽습니다.

<br>

- **② 노이즈는 조건부 생성에서도 사라지지 않습니다.** 조건부 모델도 $$ \mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 에서 출발하고, $$ \mathbf{c} $$ 는 매 스텝 네트워크 입력으로만 들어갑니다.
    - 같은 $$ \mathbf{c} $$ 에 $$ \mathbf{x}_T $$ 만 바꾸면 posterior에서 서로 다른 표본이 나옵니다.
    - 즉 출발 노이즈는 **관측이 정하지 못한 부분을 어떻게 채울 지 고르는 주사위** 역할을 합니다.
    - 무조건 생성은 관측이 아무것도 정해 주지 않는 극단적인 경우, 즉 모든 것을 주사위로 정하는 경우라고 볼 수 있습니다.

<br>

- **③ posterior의 빈칸은 prior가 채웁니다.** 식 (1.1)에서 likelihood $$ p(\mathbf{c} \mid \mathbf{x}) $$ 는 관측과 맞지 않는 장면을 걸러냅니다. 하지만 관측에 나타나지 않는 부분(가려진 뒤편, 먼 곳의 세부 모양)은 걸러낼 근거가 없으므로 prior $$ p(\mathbf{x}) $$ 가 정합니다.
    - 따라서 무조건 예제에서 확인하는 "모델이 도로 장면이 어떻게 생겼는 지 배웠는가"가, 조건부 모델이 빈칸을 그럴듯하게 채울 수 있는 바탕이 됩니다.
    - 다만 실제 조건부 diffusion은 $$ p(\mathbf{x}) $$ 와 $$ p(\mathbf{c} \mid \mathbf{x}) $$ 를 따로 배우지 않고, $$ (\mathbf{x}, \mathbf{c}) $$ 쌍으로 $$ p(\mathbf{x} \mid \mathbf{c}) $$ 를 직접 학습합니다. 식 (1.1)은 결과를 해석하는 틀로 사용합니다. 두 항을 실제로 나눠서 쓰는 방법(`classifier-free guidance`)은 조건부 생성 편에서 다룹니다.

<br>

- **④ 평가가 단순합니다.** 무조건 생성은 "만든 표본들의 분포가 진짜 데이터 분포와 같은가" 하나만 확인하면 됩니다. 조건부 생성에서는 여기에 "관측과 맞는가"와 "표본끼리의 차이가 실제 불확실도와 맞는가"가 추가됩니다. 평가 방법도 단순한 것부터 익히는 편이 좋습니다.

<br>

### **1.5. 이 시리즈의 예제 구성**

<br>

- 위 내용에 맞춰 예제를 **prior를 배우는 예제**와 **posterior를 배우는 예제**의 두 묶음으로 나누었습니다. 각 예제는 앞 예제에 새로운 것 하나만 더합니다.

<br>

| 예제 | 배우는 분포 | 입력 → 출력 | 새로 다루는 것 |
| --- | --- | --- | --- |
| 예제 1 | prior $$ p(\mathbf{x}) $$ | 노이즈 → 전방 카메라 영상 | diffusion의 기본 동작, 생성 결과 평가 방법 |
| 예제 2 | prior $$ p(\mathbf{x}) $$ | 노이즈 → IPM BEV 영상 | 카메라 기하가 들어간 표현, 예측 대상($$ \boldsymbol{\epsilon} $$ / $$ \mathbf{v} $$)의 차이 |
| 예제 3 | prior $$ p(\mathbf{x}) $$ | 3D 노이즈 → 3D 컬러 볼륨 | 3D 텐서 생성, 3D 결과의 렌더링과 평가 |
| 예제 4 | posterior $$ p(\mathbf{x} \mid \mathbf{c}) $$ | segmentation map → 전방 카메라 영상 | 조건을 넣는 방법, classifier-free guidance, regression과의 비교 |
| 예제 5 | posterior $$ p(\mathbf{x} \mid \mathbf{c}) $$ | 전방 카메라 영상 → 3D 컬러 볼륨 | 2D 관측을 3D 공간으로 올리기, 표본 간 차이로 본 불확실도 |
| 예제 6 (4편, 준비 중) | posterior $$ p(\mathbf{x} \mid \mathbf{c}) $$ | 360° 카메라 6대 → 3D 장면 | 여러 카메라의 관측 합치기 |

<br>

- 예제 1~3은 이 글에서, 예제 4~5는 2편에서 다룹니다. 3편에서는 `flow matching` 을 다루면서 예제 1(prior)과 예제 5(posterior)를 같은 조건에서 다시 학습하고, 앞의 diffusion 결과와 비교합니다.

<br>

## **2. 이 글의 표기법**

<br>

- `VAE`, `DDPM`, `DDIM` 논문과 여러 구현은 같은 대상을 서로 조금씩 다른 기호로 씁니다. 이 글에서는 아래 규칙 하나로 통일합니다.
    - 벡터는 굵은 소문자 ($$ \mathbf{x}_t, \mathbf{z}, \boldsymbol{\epsilon}, \boldsymbol{\mu} $$), 행렬은 굵은 대문자 ($$ \mathbf{I} $$), 스칼라는 이탤릭 ($$ \beta_t, \bar{\alpha}_t, \sigma_t $$)으로 씁니다. 벡터의 $$ i $$ 번째 원소는 $$ x_{t, i} $$ 처럼 씁니다.
    - 아래 첨자 $$ t $$ 는 diffusion의 time step이며 $$ t = 0 $$ 이 원본 데이터, $$ t = T $$ 가 완전한 노이즈입니다.
    - `hat` ($$ \hat{\cdot} $$) 은 **모델이 계산한 추정값**입니다. 예를 들어 $$ \hat{\mathbf{x}}_0 $$ 는 노이즈 예측값 $$ \boldsymbol{\epsilon}_\theta $$ 로부터 역산한 $$ \mathbf{x}_0 $$ 추정치입니다.
    - `tilde` ($$ \tilde{\cdot} $$) 는 **정답을 알 때 계산할 수 있는 forward posterior** $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) $$ 의 파라미터 ($$ \tilde{\boldsymbol{\mu}}_t, \tilde{\beta}_t $$) 입니다.
    - 아래 첨자 $$ \theta $$ 는 학습하는 생성 모델(decoder, denoiser), $$ \phi $$ 는 학습하는 encoder를 뜻합니다.
    - 분포 기호는 역할로 구분합니다. $$ q $$ 는 데이터에서 latent 쪽으로 가는 분포(VAE encoder, diffusion forward process), $$ p_\theta $$ 는 latent에서 데이터 쪽으로 가는 학습 분포, 아래 첨자가 없는 $$ p $$ 는 고정된 prior ($$ p(\mathbf{z}), p(\mathbf{x}_T) $$) 입니다.
    - 정규 분포는 $$ \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, \sigma^2\mathbf{I}) $$ 처럼 확률 변수를 세미콜론 앞에 씁니다.

<br>

- 이 글에서 사용하는 기호를 모두 정리하면 다음과 같습니다.

<br>

| 기호 | 의미 | 크기 |
| --- | --- | --- |
| $$ \mathbf{x}, \mathbf{x}_0 $$ | 데이터 (이미지를 펼친 벡터). diffusion에서는 $$ \mathbf{x}_0 $$ | $$ D \times 1 $$ |
| $$ \mathbf{z} $$ | VAE의 latent variable | $$ d \times 1 $$ |
| $$ \mathbf{x}_t, \mathbf{x}_{1:T} $$ | $$ t $$ 번 노이즈를 더한 데이터, 그 전체 집합 (diffusion의 latent) | $$ D \times 1 $$ |
| $$ \beta_t $$ | $$ t $$ 번째 step에서 더하는 노이즈의 분산 (noise schedule) | 스칼라, $$ 0 < \beta_t < 1 $$ |
| $$ \alpha_t, \bar{\alpha}_t $$ | $$ 1 - \beta_t $$, $$ \prod_{s=1}^{t} \alpha_s $$ ($$ \bar{\alpha}_0 := 1 $$) | 스칼라 |
| $$ \boldsymbol{\epsilon} $$ | 표준 정규 노이즈 $$ \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ | $$ D \times 1 $$ |
| $$ \tilde{\boldsymbol{\mu}}_t, \tilde{\beta}_t $$ | forward posterior $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) $$ 의 평균, 분산 | $$ D \times 1 $$, 스칼라 |
| $$ \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) $$ | 노이즈 예측 네트워크의 출력 | $$ D \times 1 $$ |
| $$ \boldsymbol{\mu}_\theta(\mathbf{x}_t, t), \sigma_t^2 $$ | reverse process $$ p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) $$ 의 평균, 분산 | $$ D \times 1 $$, 스칼라 |
| $$ \hat{\mathbf{x}}_0 $$ | $$ \boldsymbol{\epsilon}_\theta $$ 로 역산한 $$ \mathbf{x}_0 $$ 추정치 | $$ D \times 1 $$ |
| $$ f_\theta, g_\phi $$ | VAE의 decoder, encoder 네트워크 | - |
| $$ \boldsymbol{\mu}_\phi, \boldsymbol{\sigma}_\phi $$ | encoder가 출력하는 $$ q_\phi(\mathbf{z} \mid \mathbf{x}) $$ 의 평균, 표준편차 | $$ d \times 1 $$ |
| $$ \eta, \sigma_t $$ | DDIM의 확률성 조절 계수, DDIM step의 노이즈 표준편차 | 스칼라 |
| $$ \tau_0, \ldots, \tau_S $$ | DDIM이 방문하는 time step 부분 수열 ($$ \tau_0 = 0, \tau_S = T $$) | 정수 |
| $$ \mathbf{v} $$ | v-prediction의 예측 대상 (8.5절) | $$ D \times 1 $$ |
| $$ \mathbf{c} $$ | 조건 (관측). 조건부 생성은 2편에서 다룸 | - |
| $$ L $$ | Monte Carlo 샘플 개수 | 정수 |

<br>

- 코드에서는 같은 값을 변수 이름으로 부릅니다. 이 글의 예제 코드와, DDPM 공식 구현 이후 많은 오픈소스 구현이 따르는 변수 이름을 함께 정리하면 다음과 같습니다. 다른 구현을 읽을 때 대응표로 쓰시면 됩니다.

<br>

| 기호 | 이 글의 예제 코드 | 널리 쓰이는 이름 |
| --- | --- | --- |
| $$ \beta_t, \alpha_t $$ | `betas[t-1]`, `alphas[t-1]` | `betas`, `alphas` |
| $$ \bar{\alpha}_t, \bar{\alpha}_{t-1} $$ | `alpha_bars[t-1]`, `alpha_bars_prev[t-1]`, `ab(t)` | `alphas_cumprod`, `alphas_cumprod_prev` |
| $$ \sqrt{\bar{\alpha}_t}, \sqrt{1 - \bar{\alpha}_t} $$ | 그때그때 계산 | `sqrt_alphas_cumprod`, `sqrt_one_minus_alphas_cumprod` |
| $$ \tilde{\beta}_t $$ | `beta_tildes` | `posterior_variance` |
| $$ \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) $$ | `model(xt, t)` | `model_output`, `noise_pred` |
| $$ \hat{\mathbf{x}}_0 $$ | `x0_hat` | `pred_xstart`, `pred_original_sample` |

<br>

- 자료마다 기호가 달라 헷갈리기 쉬운 부분은 16장에 따로 정리하였습니다.

<br>

## **3. MLE 관점으로 다시 보는 딥러닝**

<br>

- Diffusion의 loss는 결국 `MSE` 한 줄로 끝나는데, 그 한 줄이 어디서 나왔는 지 이해하려면 **"loss = 가정한 분포의 negative log-likelihood"** 라는 관점이 먼저 필요합니다. 그 전에 `likelihood` 라는 말이 정확히 무엇을 가리키는 지부터 정리하겠습니다. 1장의 베이즈 정리에서도, 뒤의 ELBO와 2편의 guidance에서도 계속 나오는 말인데, 조건부 확률과 같은 식으로 쓰여서 헷갈리기 쉽습니다.

<br>

### **3.1. 같은 숫자를 두 방향으로 읽기 : 조건부 확률과 likelihood**

<br>

- 작은 예로 시작하겠습니다. 두 도시 A, B에서 찍은 도로 영상이 있고, 영상에 트램이 보이는 지를 관측한다고 하겠습니다. 도시 A는 트램 노선이 많아서 영상의 60%에 트램이 보이고, 도시 B는 20%에만 보입니다. 이 값들을 $$ p(\text{관측} \mid \text{도시}) $$ 로 표에 적으면 다음과 같습니다.

<br>

|  | 도시 A | 도시 B | 가로 합 |
| --- | --- | --- | --- |
| 트램이 보임 | 0.6 | 0.2 | 0.8 |
| 트램이 안 보임 | 0.4 | 0.8 | 1.2 |
| **세로 합** | **1** | **1** |  |

<br>

- 표의 네 숫자는 하나인데, **어느 쪽을 고정하고 읽느냐**에 따라 이름이 달라집니다.
    - **세로로 읽기 (도시를 고정)** : "도시 A라면 트램이 보일 확률은 0.6, 안 보일 확률은 0.4" 입니다. 고정한 것은 조건(도시)이고, 변하는 것은 관측입니다. 가능한 관측을 모두 더하면 반드시 1이 되는, 관측에 대한 **확률분포**입니다. 이것이 `조건부 확률` 입니다.
    - **가로로 읽기 (관측을 고정)** : "트램이 보였다. 이 관측이 도시 A에서 나올 가능성은 0.6, 도시 B에서 나올 가능성은 0.2" 입니다. 고정한 것은 이미 일어난 관측이고, 변하는 것은 조건(도시)입니다. 이렇게 읽은 값을 `likelihood` 라고 합니다.
- 가로 합을 보면 0.8, 1.2로 1이 아닙니다. likelihood는 **도시에 대한 확률분포가 아니기** 때문입니다. "트램이 보였으니 도시 A일 확률이 0.6" 이라고 읽으면 틀립니다. 0.6은 "도시 A라는 가정이 이 관측을 얼마나 잘 설명하는가" 를 나타내는 점수입니다.
- 가로 합이 1이 아닌 이유는, 두 숫자가 **서로 다른 가정 아래에서** 계산한 값이기 때문입니다. 0.6은 "A라면" 이라는 세계에서, 0.2는 "B라면" 이라는 세계에서 잰 값이므로 더하는 것 자체에 의미가 없고, **비교만** 할 수 있습니다. 용의자가 둘인 사건에서 "이 사람이 범인이라면 이런 발자국이 남을 가능성" 을 사람마다 따져 보는 것과 같습니다. 그 점수만으로는 "이 사람이 범인일 확률" 이 나오지 않습니다.

<br>

- 그렇다면 확률도 아닌 이 점수를 어디에 쓸까요? **측정을 보고, 그 측정을 만든 숨은 원인을 알아내는 데** 씁니다. $$ p(o \mid \theta) $$ 에서 세로선의 왼쪽 $$ o $$ 는 눈으로 확인한 측정이고, 오른쪽 $$ \theta $$ 는 측정을 만들어 냈지만 직접 볼 수는 없는 원인입니다.
    - 조건부 확률은 **원인 → 측정** 방향입니다. 원인을 알 때 어떤 측정이 나올 지 예측합니다.
    - likelihood는 **측정 → 원인** 방향입니다. 측정은 이미 나왔고, 원인 후보마다 "이 원인이었다면 이 측정이 나왔을까" 를 따져서 원인을 추리합니다. 점수가 가장 높은 후보를 고르는 것이 MLE입니다.
- 사실 우리는 일상에서 늘 이렇게 판단합니다. 아침에 나왔더니 도로가 젖어 있습니다. "밤새 비가 왔다면 도로가 젖어 있는 것이 당연하고, 아무 일도 없었다면 도로가 젖어 있을 리 없다" 고 생각해서 비가 왔다고 판단합니다. 측정(젖은 도로)을 가장 잘 설명하는 원인(비)을 고른 것이니 MLE입니다.
- 같은 예에서 MLE의 한계도 보입니다. "살수차가 지나갔다" 도 도로가 젖은 것을 똑같이 잘 설명합니다. likelihood만으로는 비와 살수차를 가를 수 없고, 이 때 판단을 정하는 것은 "평소에 어느 쪽이 더 흔한가", 즉 prior입니다. 아래에서 이 부분을 숫자로 보겠습니다.

<br>

- 기호로 정리하면, 관측을 $$ o $$, 바꿔 가며 볼 대상을 $$ \theta $$ 라고 할 때 두 값은 **같은 식**이고 함수로 보는 변수만 다릅니다.

<br>

- $$ \mathcal{L}(\theta \,; \, o):= p(o \mid \theta), \qquad \sum_{o} p(o \mid \theta) = 1, \qquad \sum_{\theta} \mathcal{L}(\theta \,; \, o) \neq 1 \tag{3.1} $$

<br>

- 관측에 대한 합은 언제나 1이지만, $$ \theta $$ 에 대한 합은 일반적으로 1이 아닙니다. 연속적인 경우도 같습니다. 예를 들어 동전의 앞면 확률이 $$ q $$ 일 때 앞면이 나올 확률은 $$ p(\text{앞} \mid q) = q $$ 입니다. 이것을 $$ q $$ 의 함수로 보면 $$ \int_0^1 q \, dq = 1/2 $$ 이므로 역시 확률밀도가 아닙니다.

<br>

- likelihood가 확률분포가 아니라면, "관측을 보고 도시가 어디일 확률" 은 어떻게 구할까요? 여기에 1장의 베이즈 정리가 필요합니다. 두 도시의 영상이 데이터에 섞여 있는 비율(prior)이 A 20%, B 80%라고 하겠습니다. 트램이 보였을 때,

<br>

- $$ \begin{aligned} p(\text{A} \mid \text{트램}) & = \frac{0.6 \times 0.2}{0.6 \times 0.2 + 0.2 \times 0.8} = \frac{0.12}{0.28} \approx 0.43 \\ p(\text{B} \mid \text{트램}) & = \frac{0.16}{0.28} \approx 0.57 \end{aligned} \tag{3.2} $$

<br>

- 먼저 prior가 같은 경우(A, B 각 50%)를 생각해 보면, posterior는 0.6 : 0.2 = 3 : 1의 비율 그대로 0.75 : 0.25가 됩니다. **prior가 같으면 likelihood의 비율이 그대로 posterior의 비율**이고, 합이 1이 되게 나눠 주기만 하면 됩니다. 그래서 prior를 모르거나 모두 같다고 볼 때는 likelihood를 비교하는 것만으로 충분합니다.
- 그런데 prior가 다르면 결론이 바뀔 수 있습니다. 위 계산에서 likelihood만 보면 도시 A가 관측을 3배 더 잘 설명하는데도, B의 영상이 4배 많기 때문에 posterior로는 **도시 B일 가능성이 더 높습니다.** 정리하면 다음과 같습니다.
    - **likelihood만으로 고르기** : 관측을 가장 잘 설명하는 $$ \theta $$ 를 고릅니다. 이것이 `MLE` 이고, 여기서는 A입니다.
    - **posterior로 고르기** : likelihood에 prior를 곱한 값이 가장 큰 $$ \theta $$ 를 고릅니다. 이것이 `MAP` 이고, 여기서는 B입니다.
    - 곱한 값을 전체 합(식 (3.2)의 분모, 식 (1.1)의 $$ p(o) $$ )으로 나누면 비로소 $$ \theta $$ 에 대한 확률분포가 됩니다. 가로 합이 1이 아니던 likelihood가 확률이 되는 단계입니다.

<br>

- likelihood와 posterior를 나란히 놓으면 차이가 분명해집니다. 관측을 $$ o $$, 모르는 원인을 $$ \theta $$ 로 두겠습니다.

<br>

|  | 식 | 세로선 왼쪽 | 세로선 오른쪽 | 바꿔 가며 보는 것 | $$ \theta $$ 에 대한 합 |
| --- | --- | --- | --- | --- | --- |
| likelihood | $$ p(o \mid \theta) $$ | 관측 $$ o $$ | 모르는 원인 $$ \theta $$ | 오른쪽의 $$ \theta $$ | 1이 아님 (점수) |
| posterior | $$ p(\theta \mid o) $$ | 모르는 원인 $$ \theta $$ | 관측 $$ o $$ | 왼쪽의 $$ \theta $$ | 1 (확률분포) |

<br>

- 두 경우 모두 관측 $$ o $$ 는 이미 정해져 있고, 바꿔 가며 보는 것은 모르는 $$ \theta $$ 입니다. 다른 것은 $$ \theta $$ 가 세로선의 어느 쪽에 있느냐 뿐입니다.
    - likelihood에서는 $$ \theta $$ 가 **조건 자리(오른쪽)** 에 있습니다. $$ \theta $$ 를 바꾸는 것은 가정을 바꾸는 것이므로, 값들은 가정마다 매긴 점수일 뿐입니다.
    - posterior에서는 $$ \theta $$ 가 **확률을 따지는 자리(왼쪽)** 에 있습니다. 그래서 $$ \theta $$ 에 대한 확률분포이고, 실제로 알고 싶은 "관측을 보니 원인이 $$ \theta $$ 일 확률" 입니다.
    - 둘은 식 (1.1)의 베이즈 정리로 이어집니다. likelihood에 prior를 곱하고 $$ p(o) $$ 로 나누면 posterior가 됩니다.
- 위에서 "세로선의 왼쪽은 측정, 오른쪽은 원인" 이라고 한 것은 **likelihood를 읽을 때의 관례**입니다. 세로선의 일반적인 의미는 "오른쪽은 고정해 둔 것, 왼쪽은 확률을 따지는 것" 이고, 어느 쪽이 관측인 지는 정의에 들어 있지 않습니다. 실제로 이 시리즈에는 관측이 오른쪽에 있는 식도 많습니다.

<br>

| 식 | 세로선 왼쪽 | 세로선 오른쪽 | 관측된 쪽 |
| --- | --- | --- | --- |
| 1장의 likelihood $$ p(\mathbf{c} \mid \mathbf{x}) $$ | 카메라 관측 | 장면 | 왼쪽 |
| 1장의 posterior $$ p(\mathbf{x} \mid \mathbf{c}) $$ | 장면 | 카메라 관측 | 오른쪽 |
| 3.2절의 분류 모델 $$ p(y \mid \mathbf{x}) $$ | 레이블 | 입력 영상 | 오른쪽 (추론할 때) |
| 6장의 forward process $$ q(\mathbf{x}_t \mid \mathbf{x}_0) $$ | 노이즈가 섞인 영상 | 원본 영상 | 둘 다 (학습할 때) |

<br>

- 이 구분은 이 시리즈 전체에서 계속 쓰입니다.
    - **3.2절의 loss** : $$ \theta $$ 자리에 네트워크 가중치 $$ \mathbf{w} $$ 가 들어갑니다. 학습 데이터(관측)를 고정하고 그 데이터를 가장 잘 설명하는 $$ \mathbf{w} $$ 를 찾는 것, 즉 가로로 읽어서 최댓값을 찾는 것이 학습입니다.
    - **1장의 식 (1.1)** : $$ \theta $$ 자리에 장면 $$ \mathbf{x} $$ 가 들어갑니다. 관측(카메라 영상) $$ \mathbf{c} $$ 를 고정하고 $$ p(\mathbf{c} \mid \mathbf{x}) $$ 를 장면의 함수로 읽으면, 관측과 맞지 않는 장면을 걸러내는 점수가 됩니다. 이것만으로는 장면에 대한 분포가 아니므로 prior $$ p(\mathbf{x}) $$ 를 곱해야 생성할 분포가 됩니다.
    - **2편의 classifier-free guidance** : likelihood 점수를 $$ w $$ 제곱해서 "관측과 맞는 장면" 쪽을 더 강조합니다. 확률분포가 아니라 점수이므로 제곱해도 의미가 통합니다.

<br>

### **3.2. loss는 가정한 분포의 negative log-likelihood**

<br>

- 입력 $$ \mathbf{x} $$ 와 레이블 $$ y $$ 가 있을 때, 네트워크 $$ f_\mathbf{w} $$ 의 출력을 **레이블 분포의 파라미터**로 해석해 보겠습니다.
    - 이진 분류라면 $$ y \in \{0, 1\} $$ 이므로 레이블이 `Bernoulli` 분포를 따른다고 가정하고, 네트워크 출력 $$ q = f_\mathbf{w}(\mathbf{x}) $$ 를 "$$ y = 1 $$ 일 확률"로 봅니다.
    - 회귀라면 레이블이 `Gaussian` 분포를 따른다고 가정하고, 네트워크 출력을 그 평균으로 봅니다.

<br>

- 이 때 $$ p(y \mid f_\mathbf{w}(\mathbf{x})) $$ 를 $$ y $$ 가 아닌 $$ \mathbf{w} $$ 의 함수로 보면 3.1절의 `likelihood` 가 됩니다. 관측한 데이터가 나올 가능성을 가장 크게 만드는 $$ \mathbf{w} $$ 를 찾는 것이 `MLE(Maximum Likelihood Estimation)` 이고, 데이터가 서로 독립이면 다음을 최소화하는 문제가 됩니다.

<br>

- $$ \mathbf{w}^{*} = \arg \min_{\mathbf{w}} \; - \frac{1}{N} \sum_{n=1}^{N} \log p \left( y_n \mid f_\mathbf{w}(\mathbf{x}_n) \right) \tag{3.3} $$

<br>

- 식 (3.3)이 실제로 어떻게 쓰이는 지 이진 분류로 따라가 보겠습니다. 영상 $$ \mathbf{x} $$ 에 보행자가 있으면 $$ y = 1 $$, 없으면 $$ y = 0 $$ 이고, 네트워크의 출력 $$ q = f_\mathbf{w}(\mathbf{x}) \in (0, 1) $$ 을 "보행자가 있을 확률" 로 둡니다. Bernoulli 분포의 두 경우를 한 식으로 쓰면 다음과 같습니다.

<br>

- $$ p(y \mid q) = q^{\, y}(1 - q)^{1-y} \tag{3.4} $$

<br>

- $$ y = 1 $$ 을 넣으면 $$ q $$, $$ y = 0 $$ 을 넣으면 $$ 1 - q $$ 가 남습니다. 지수가 0이 되는 쪽이 1이 되어 사라지기 때문에, 정답 레이블에 해당하는 확률만 골라내는 식입니다.
- 이 식이 왜 likelihood인 지가 핵심입니다.
    - $$ q $$ 는 네트워크가 내놓은 값이므로 $$ p(y \mid q) = p \left( y \mid f_\mathbf{w}(\mathbf{x}) \right) $$ 이고, 이 값은 가중치 $$ \mathbf{w} $$ 가 바뀌면 함께 바뀝니다.
    - 학습할 때 영상 $$ \mathbf{x} $$ 와 레이블 $$ y $$ 는 이미 주어진 관측이라 고정입니다. 바꿀 수 있는 것은 $$ \mathbf{w} $$ 뿐입니다.
    - 따라서 식 (3.4)를 $$ \mathbf{w} $$ 의 함수로 읽는 것은 3.1절 표를 **가로로 읽는 것**과 같습니다. 관측을 고정하고, 원인 후보를 바꿔 가며 점수를 매기는 것입니다.

<br>

|  | 3.1절의 도시 추리 | 이진 분류의 학습 |
| --- | --- | --- |
| 고정한 관측 | 영상에 트램이 보였다 | 이 영상의 레이블은 "보행자 있음" 이다 |
| 바꿔 가며 보는 후보 | 도시 A, B | 가중치 $$ \mathbf{w} $$ (무수히 많은 후보) |
| 고르는 기준 | 트램이 보일 확률이 가장 큰 도시 | 정답 레이블이 나올 확률이 가장 큰 $$ \mathbf{w} $$ |

<br>

- 학습 데이터가 $$ N $$ 개이면, 가중치 $$ \mathbf{w} $$ 가 정해졌을 때 각 데이터의 레이블은 서로 영향을 주지 않는다고(조건부 독립) 가정합니다. 그러면 전체 데이터의 likelihood는 각 데이터의 확률을 곱한 것이고, 곱은 다루기 어려우므로 log를 취해 합으로 바꿉니다. log는 증가함수라서 최댓값의 위치가 바뀌지 않습니다.

<br>

- $$ \mathcal{L}(\mathbf{w}) = \prod_{n=1}^{N} q_n^{\, y_n}(1 - q_n)^{1-y_n}, \qquad q_n = f_\mathbf{w}(\mathbf{x}_n) \tag{3.5} $$

<br>

- $$ -\frac{1}{N} \log \mathcal{L}(\mathbf{w}) = \frac{1}{N} \sum_{n=1}^{N} \left[ - y_n \log q_n - (1 - y_n) \log (1 - q_n) \right] \tag{3.6} $$

<br>

- 식 (3.6)이 이진 분류에서 쓰는 `BCE` 입니다. likelihood를 최대화하는 것과 BCE를 최소화하는 것은 같은 일입니다. 숫자로 보면, 보행자가 있는 영상에 네트워크가 $$ q = 0.9 $$ 를 내면 그 데이터의 loss는 $$ -\log 0.9 \approx 0.11 $$ 이고, $$ q = 0.2 $$ 를 내면 $$ -\log 0.2 \approx 1.61 $$ 입니다. 정답에 준 확률이 낮을수록 loss가 커집니다.
- 이 관점에서 학습을 다시 말하면 미묘하지만 중요한 차이가 생깁니다. 흔히 "이 입력에는 이 정답이 나오도록 학습한다" 고 말하지만, 더 정확히는 **"이 입력에서 정답 레이블이 나올 확률을 키우도록 학습한다"** 입니다. 네트워크는 "보행자다" 라는 답 하나를 내는 것이 아니라 "보행자일 확률 0.9" 라는 **분포**를 내놓고, 학습은 그 분포가 정답 쪽에 더 많은 확률을 두게 만드는 과정입니다.

<br>

- 한 가지 짚어 둘 점이 있습니다. likelihood 식 (3.4)는 따로 만든 식이 아니라 **Bernoulli 분포의 확률 식 그 자체**입니다. 레이블이 Bernoulli 분포를 따른다고 가정했기 때문에 그 분포의 식이 그대로 likelihood가 되고, 다만 3.1절처럼 $$ y $$ 가 아니라 $$ \mathbf{w} $$ 의 함수로 읽을 뿐입니다. 그렇다면 **레이블이 다른 분포를 따른다고 가정하면 likelihood도, loss도 달라집니다.** 다음 절에서 이것을 확인합니다.

<br>

### **3.3. 같은 레이블, 다른 가정 : Gaussian과 Laplace**

<br>

- 레이블 분포의 가정을 바꾸면 네트워크 출력 $$ q $$ 의 의미도 바뀝니다. 아래 그림은 세 가지 가정에서 $$ q $$ 가 분포의 무엇을 정하는 지를 보여 줍니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/mle/mle_distributions.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- **Bernoulli** (왼쪽) : $$ y $$ 는 0 또는 1만 가능하고, 두 막대의 높이가 $$ 1 - q $$ 와 $$ q $$ 입니다. 출력 $$ q $$ 는 "$$ y = 1 $$ 일 확률" 입니다. 3.2절의 경우입니다.
- **Gaussian** (가운데) : $$ y $$ 가 실수 전체에서 값을 가질 수 있고, 출력 $$ q $$ 는 종 모양 분포의 **중심(평균)** 입니다. 폭 $$ \sigma $$ 는 고정합니다.
- **Laplace** (오른쪽) : 역시 실수 전체에서 값을 가지고, 출력 $$ q $$ 는 분포의 **중심(위치)** 입니다. 회색 점선은 분산을 같게 맞춘 Gaussian입니다. 가운데가 더 뾰족하고 양 끝(꼬리)이 더 두껍습니다.

<br>

- **Gaussian을 가정하면** : 레이블 $$ y $$ 가 평균 $$ q = f_\mathbf{w}(\mathbf{x}) $$, 분산 $$ \sigma^2 $$ 인 Gaussian을 따른다고 가정합니다. 데이터 하나의 negative log-likelihood를 한 단계씩 풀면 다음과 같습니다.

<br>

- $$ \begin{aligned} - \log \mathcal{N}(y \,; \, q, \sigma^2) & = -\log \left( \frac{1}{\sqrt{2 \pi \sigma^2}} \exp \left( -\frac{(y-q)^2}{2 \sigma^2} \right) \right) \\ & = \underbrace{\frac{1}{2} \log (2 \pi \sigma^2)}_{\mathbf{w} \text{와 무관}} + \frac{1}{2 \sigma^2}(y - q)^2 \end{aligned} \tag{3.7} $$

<br>

- 첫 항은 $$ \mathbf{w} $$ 가 들어 있지 않으므로 최소화에 영향이 없어 버립니다. 둘째 항의 $$ 1 / (2 \sigma^2) $$ 은 양의 상수이므로 곱해져 있어도 최솟값의 위치가 바뀌지 않습니다(학습률의 크기만 바꾸는 효과입니다). 남는 것은 $$ (y - q)^2 $$ 이고, $$ N $$ 개 데이터에 대해 평균을 내면 **MSE** 입니다.
- 이 유도는 $$ \sigma $$ 를 고정했기 때문에 가능했습니다. 네트워크가 $$ q $$ 와 함께 $$ \sigma $$ 까지 출력하게 하면 첫 항이 상수가 아니게 되어, 데이터마다 얼마나 불확실한 지를 함께 배우는 loss가 됩니다. MSE는 "모든 데이터의 불확실성이 같다" 는 가정이 숨어 있는 loss인 셈입니다.

<br>

- **Laplace를 가정하면** : Laplace 분포는 위치 $$ \mu $$ 와 폭 $$ b > 0 $$ 로 정해지며 확률밀도는 다음과 같습니다.

<br>

- $$ \mathrm{Laplace}(y \,; \, \mu, b) = \frac{1}{2 b} \exp \left( -\frac{\left\lvert y - \mu \right\rvert}{b} \right) \tag{3.8} $$

<br>

- Gaussian과 비교하면 지수 안이 제곱 $$ (y - \mu)^2 $$ 대신 절댓값 $$ \lvert y - \mu \rvert $$ 입니다. 그래서 두 가지 성질이 생깁니다.
    - **중심이 뾰족합니다.** 절댓값은 $$ y = \mu $$ 에서 꺾이므로 분포의 꼭대기도 둥글지 않고 뾰족합니다.
    - **꼬리가 두껍습니다.** 중심에서 멀어질 때 Gaussian은 $$ e^{- (\text{거리})^2} $$ 으로, Laplace는 $$ e^{- \text{거리}} $$ 로 줄어듭니다. 거리가 커질수록 제곱이 훨씬 빨리 커지므로, Gaussian은 중심에서 먼 값을 "거의 일어날 수 없는 일" 로 보고 Laplace는 "드물지만 있을 수 있는 일" 로 봅니다.
    - 분산은 $$ 2 b^2 $$ 입니다. 위 그림의 오른쪽은 $$ \sigma^2 = 2 b^2 $$ 이 되도록 맞춰서 그린 것입니다.
- 출력 $$ q $$ 를 위치 $$ \mu $$ 로 두고 negative log-likelihood를 구하면,

<br>

- $$ -\log \mathrm{Laplace}(y \,; \, q, b) = \underbrace{\log (2 b)}_{\mathbf{w} \text{와 무관}} + \frac{1}{b} \lvert y - q \rvert \tag{3.9} $$

<br>

- Gaussian과 같은 이유로 상수와 $$ 1/b $$ 를 지우면 $$ \lvert y - q \rvert $$ 가 남고, 평균을 내면 **MAE** 입니다.

<br>

- 그렇다면 MSE로 학습한 출력과 MAE로 학습한 출력은 무엇이 다를까요? 같은 입력에 대해 레이블이 여러 값 $$ y_1, \ldots, y_N $$ 으로 흩어져 있을 때, 하나의 출력 $$ c $$ 로 loss를 최소화하는 값을 구해 보면 차이가 드러납니다.

<br>

- $$ \text{MSE : } \; \; \frac{d}{dc} \sum_{n}(y_n - c)^2 = -2 \sum_{n}(y_n - c) = 0 \; \; \Rightarrow \; \; c = \frac{1}{N} \sum_n y_n \; \; \text{(평균)} \tag{3.10} $$

<br>

- $$ \text{MAE : } \; \; \frac{d}{dc} \sum_{n} \lvert y_n - c \rvert = -\sum_{n} \mathrm{sign}(y_n - c) = 0 \; \; \Rightarrow \; \; c = \text{중앙값} \tag{3.11} $$

<br>

- 식 (3.11)의 조건 $$ \sum_n \mathrm{sign}(y_n - c) = 0 $$ 은 "$$ c $$ 보다 큰 값의 개수와 작은 값의 개수가 같다" 는 뜻이므로 $$ c $$ 는 중앙값입니다. 즉 **MSE는 조건부 평균을, MAE는 조건부 중앙값을** 배웁니다.
- 차이는 튀는 값(outlier)이 있을 때 분명해집니다. 레이블이 $$ \{1, 2, 3, 4, 100\} $$ 이면 평균은 22, 중앙값은 3입니다. MSE는 100 하나에 끌려가지만 MAE는 거의 영향을 받지 않습니다. 위에서 본 꼬리의 차이와 같은 이야기입니다. Gaussian은 100 같은 값을 거의 불가능한 일로 보기 때문에 그것을 설명하려고 중심을 크게 옮기고, Laplace는 드물게 있을 수 있는 일로 보기 때문에 덜 끌려갑니다. gradient로 보면 MSE는 오차에 비례하는 크기로, MAE는 오차의 크기와 상관없이 $$ \pm 1 $$ 로 당깁니다.
- 1.3절의 regression 이야기와도 연결됩니다. L2 regression은 가능한 답들의 평균을 내서 흐릿해졌습니다. L1으로 바꾸면 평균 대신 중앙값이 되어 튀는 값에는 강해지지만, **여전히 답을 하나만 내놓는다**는 점은 같습니다. 가능한 장면이 여러 개인 문제를 loss를 바꾸는 것만으로 풀 수 없는 이유이고, 분포에서 표본을 뽑는 생성 모델이 필요한 이유입니다.

<br>

### **3.4. 같은 정답에 대한 세 loss 비교 : 이진 분류에는 왜 BCE인가**

<br>

- 이진 분류에도 MSE나 MAE를 쓸 수는 있습니다. 레이블이 Gaussian이나 Laplace를 따른다고 가정하는 셈입니다. 정답이 $$ y = 1 $$ 인 데이터 하나에 대해 세 가정의 loss를 나란히 쓰면 다음과 같습니다.

<br>

| 가정 | 네트워크가 내놓는 것 | loss (정답 $$ y = 1 $$) |
| --- | --- | --- |
| Bernoulli | $$ y = 1 $$ 일 **확률** $$ q $$ | $$ -\log q $$ |
| Gaussian | $$ y $$ 의 **평균** $$ q $$ | $$ (1 - q)^2 $$ |
| Laplace | $$ y $$ 의 **중앙값** $$ q $$ | $$ \lvert 1 - q \rvert $$ |

<br>
<center><img src="../assets/img/dl/concept/diffusion/mle/mle_loss_compare.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- **왼쪽 그래프 (loss의 크기)** : 정답에 준 확률 $$ q $$ 가 0에 가까울수록, 즉 확신을 가지고 틀릴수록 BCE는 무한대로 커지지만 MSE와 MAE는 1을 넘지 못합니다. BCE는 "확신을 가진 오답" 을 훨씬 무겁게 벌줍니다.
- **오른쪽 그래프 (gradient의 크기)** : 실제 차이는 학습 신호에서 더 크게 납니다. 분류 네트워크는 보통 마지막 값 $$ z $$ 에 sigmoid를 씌워 $$ q = \sigma(z) $$ 를 만들고, sigmoid의 미분은 $$ dq/dz = q(1 - q) $$ 입니다. 세 loss를 $$ z $$ 로 미분하면,

<br>

- $$ \begin{aligned} \text{BCE : } \; \; \frac{\partial}{\partial z}(-\log q) & = -\frac{1}{q} \cdot q(1 - q) = q - 1 \\ \text{MSE : } \; \; \frac{\partial}{\partial z}(1 - q)^2 & = -2(1 - q) \cdot q(1 - q) \\ \text{MAE : } \; \; \frac{\partial}{\partial z} \lvert 1 - q \rvert & = -q(1 - q) \end{aligned} \tag{3.12} $$

<br>

- BCE에서는 sigmoid의 미분 $$ q(1 - q) $$ 가 $$ -\log $$ 의 미분 $$ 1/q $$ 와 약분되어 gradient가 단순히 $$ q - y $$ (예측과 정답의 차이)가 됩니다. MSE와 MAE에는 $$ q(1 - q) $$ 가 그대로 남습니다. 이 값은 $$ q $$ 가 0이나 1에 가까우면 0에 가까워지므로, **완전히 틀렸을 때($$ q \approx 0 $$) 오히려 학습 신호가 거의 사라집니다.** 가장 많이 배워야 할 데이터에서 학습이 멈추는 것입니다. BCE는 이 경우 gradient의 크기가 1에 가까워 가장 강하게 고칩니다.
- 근본적인 이유는 가정이 데이터와 맞는가입니다. 이진 레이블은 0과 1 두 값만 가지는데, Gaussian과 Laplace는 1.3이나 -0.2 같은 값도 나올 수 있다고 가정합니다. **레이블의 실제 모양에 맞는 가정(Bernoulli)에서 나온 loss가 BCE이기 때문에** 이진 분류에서는 BCE가 여러 면에서 좋습니다.

<br>

- 지금까지를 정리하면, 다음 세 문장은 같은 말입니다.
    - 이 입력에 대해 정답에 맞는 출력을 내도록 학습한다.
    - loss를 최소화한다.
    - 정답 레이블의 likelihood를 최대화한다.
- 그리고 loss를 직접 고안할 필요 없이, **레이블이 어떤 분포를 따르는 것이 적절한 지만 정하면** loss는 그 분포의 negative log-likelihood로 따라 나옵니다.

<br>

- 정리하면, 식 (3.3)에 어떤 분포를 넣느냐에 따라 익숙한 loss가 그대로 나옵니다.

<br>

| 가정한 레이블 분포 | $$ -\log p(y \mid f_\mathbf{w}(\mathbf{x})) $$ | 결과 loss |
| --- | --- | --- |
| Bernoulli($$ q $$) | $$ -y \log q - (1 - y) \log (1 - q) $$ | BCE |
| Categorical | $$ -\sum_k y_k \log q_k $$ | CE |
| Gaussian($$ \mu, \sigma^2 $$), $$ \sigma $$ 고정 | $$ \frac{(y - \mu)^2}{2 \sigma^2} + \text{const} $$ | MSE |
| Laplace($$ \mu, b $$), $$ b $$ 고정 | $$ \frac{\left\lvert y - \mu \right\rvert}{b} + \text{const} $$ | MAE |

<br>

- 즉, 분류(BCE, CE)와 회귀(MSE, MAE)는 서로 다른 문제처럼 보이지만 **둘 다 MLE를 한 것**입니다. 표의 loss들은 모두 `NLL(Negative Log-Likelihood)` 이고 **가정한 분포만 다릅니다.** 뒤에서 diffusion의 loss가 MSE로 정리되는 것도 같은 이유입니다. reverse process의 한 step을 가우시안으로 가정하기 때문입니다(8장).

### **3.5. 출력을 보는 관점의 전환 : 값이 아니라 분포**

<br>

- 지금까지는 네트워크의 출력을 "레이블과 비슷해야 하는 어떤 값" 으로 생각했습니다. 그런데 3.2~3.4절을 거치고 나면 출력의 정체가 달라 보입니다. 출력은 **레이블 분포의 파라미터**입니다. Bernoulli라면 확률 $$ q $$, Gaussian이라면 평균(필요하면 분산까지), Laplace라면 위치입니다.
- 다시 말해 네트워크가 하는 일은 값 하나를 맞히는 것이 아니라, **입력마다 그 입력에 맞는 레이블의 분포 $$ p(y \mid \mathbf{x}) $$ 를 추정하는 것**입니다. 출력한다는 것과 추정한다는 것이 같은 말이 됩니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/mle/mle_output_view.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 회색 점은 입력 $$ x $$ 와 레이블 $$ y $$ 의 쌍이고(설명용 합성 데이터), 파란 직선은 네트워크가 내놓는 평균, 파란 종 모양은 각 입력에서 네트워크가 추정한 $$ p(y \mid x) $$ 입니다.
    - **왼쪽 (MSE)** : 3.3절처럼 분산을 고정하면 모든 입력에서 종의 폭이 같습니다. 그런데 이 데이터는 $$ x $$ 가 클수록 레이블이 더 넓게 퍼져 있어서, 작은 $$ x $$ 에서는 종이 너무 넓고 큰 $$ x $$ 에서는 너무 좁습니다.
    - **오른쪽** : 네트워크가 평균 $$ \mu_\mathbf{w}(x) $$ 와 함께 표준편차 $$ \sigma_\mathbf{w}(x) $$ 도 출력하게 한 경우입니다. 이 때의 negative log-likelihood는 식 (3.7)에서 상수로 지웠던 항이 살아납니다.

<br>

- $$ -\log \mathcal{N} \left( y \,; \, \mu_\mathbf{w}(x), \sigma_\mathbf{w}(x)^2 \right) = \log \sigma_\mathbf{w}(x) + \frac{\left( y - \mu_\mathbf{w}(x) \right)^2}{2 \sigma_\mathbf{w}(x)^2} + \text{const} \tag{3.13} $$

<br>

- 둘째 항만 보면 $$ \sigma $$ 를 키울수록 loss가 줄지만, 첫째 항 $$ \log \sigma $$ 가 무작정 키우는 것을 막습니다. 두 항이 균형을 이루는 곳은 $$ \sigma^2 $$ 이 실제 오차의 제곱과 같아지는 곳이므로, 네트워크는 레이블이 많이 퍼진 입력에서는 넓은 종을, 덜 퍼진 입력에서는 좁은 종을 내놓게 됩니다. 출력이 분포라는 관점이 아니면 생각하기 어려운 결과입니다.

<br>

- 분포를 추정했다면 할 수 있는 일이 하나 더 생깁니다. **그 분포에서 샘플링**하는 것입니다. 오른쪽 그림의 주황색 점은 같은 입력 $$ x = 9 $$ 에서 추정한 분포로부터 뽑은 표본 5개입니다. 입력이 같아도 뽑을 때마다 다른 값이 나옵니다. 지금까지의 "고정된 입력 → 고정된 출력" 에서 벗어나는 이 성질이 생성 모델의 출발점입니다.

<br>

- 그렇다면 레이블 $$ y $$ 가 영상일 때 이 방법을 그대로 쓰면 영상이 생성될까요? 영상의 각 픽셀이 서로 독립인 Gaussian을 따른다고 가정하고, 네트워크가 픽셀마다 평균을 출력해 거기서 샘플링한다고 해 보겠습니다.
    - 평균은 1.3절에서 본 것처럼 가능한 영상들의 평균이라 흐릿합니다.
    - 샘플링은 그 흐릿한 영상의 픽셀마다 **서로 무관한 노이즈**를 더하는 것일 뿐입니다. 결과는 흐릿한 영상 위에 잡음이 낀 모습이지, 차 한 대가 통째로 다른 색으로 바뀌는 식의 그럴 듯한 다른 영상이 아닙니다.
- 실제 영상의 픽셀들은 서로 강하게 얽혀 있습니다. 차 한 대를 이루는 수천 개의 픽셀은 함께 움직입니다. 이런 얽힘을 담은 분포는 수만 차원에서 정의되어야 하고, Bernoulli나 Gaussian처럼 식 한 줄로 쓸 수 없습니다. 이 글의 나머지는 **단순한 분포로부터 이런 복잡한 분포를 만드는 방법**에 대한 이야기입니다.
    - 5장의 VAE는 저차원의 단순한 분포에서 뽑은 값을 네트워크로 영상까지 펼칩니다.
    - 6장 이후의 diffusion은 노이즈를 조금씩 걷어 내는 한 step을 Gaussian으로 둡니다. 한 step의 분포는 **평균을 네트워크가 출력하는 Gaussian**으로, 이 절의 관점 그대로입니다. 단순한 분포를 1000번 이어 붙여서 복잡한 영상의 분포를 만듭니다. 8장에서 diffusion의 loss가 MSE로 정리되는 것도 이 때문입니다.

<br>

### **3.6. 정리 : 모든 loss를 담는 하나의 식**

<br>

- 3장의 내용을 하나의 흐름으로 묶어 보겠습니다. $$ n $$ 번째 데이터 $$ (\mathbf{x}_n, y_n) $$ 에 대해 네트워크가 하는 일은 다음과 같습니다.

<br>

- $$ \mathbf{x}_n \; \; \xrightarrow{\quad f_\mathbf{w} \quad} \; \; f_\mathbf{w}(\mathbf{x}_n) = \text{분포의 파라미터} \; \; \longrightarrow \; \; p \left( y \mid f_\mathbf{w}(\mathbf{x}_n) \right) \; \; \longrightarrow \; \; \text{정답 } y_n \text{ 에서의 값} $$

<br>

- 이 흐름을 모든 데이터에 대해 모은 것이 식 (3.3)의 목적함수입니다.

<br>

- $$ L(\mathbf{w}) = -\frac{1}{N} \sum_{n=1}^{N} \log p \left( y_n \mid f_\mathbf{w}(\mathbf{x}_n) \right) $$

<br>

- BCE, CE, MSE, MAE, 그리고 식 (3.13)의 분산까지 추정하는 loss가 모두 이 식의 특수한 경우입니다. 식의 각 부분이 왜 그 자리에 있는 지 안쪽부터 읽어 보면 다음과 같습니다.

<br>

| 부분 | 의미 | 왜 필요한가 |
| --- | --- | --- |
| $$ f_\mathbf{w}(\mathbf{x}_n) $$ | 네트워크 출력 | 정답이 아니라 분포의 파라미터 (3.5절) |
| $$ p(\cdot \mid f_\mathbf{w}(\mathbf{x}_n)) $$ | 가정한 레이블 분포 | Bernoulli, Gaussian, Laplace 중 무엇을 가정하느냐가 loss의 모양을 정함 (3.3절) |
| $$ p(y_n \mid f_\mathbf{w}(\mathbf{x}_n)) $$ | 실제 정답에서의 확률 | 이 데이터 하나의 likelihood (3.1절, 가로로 읽기) |
| $$ \sum_n $$ | 데이터 전체 | $$ \mathbf{w} $$ 가 정해지면 데이터끼리 조건부 독립이므로 전체 likelihood는 곱이고, log를 취하면 합 |
| $$ \log $$ | 곱 → 합 | 최댓값의 위치는 그대로 두면서 계산을 쉽게 함. 확률을 수천 번 곱하면 컴퓨터가 표현할 수 있는 가장 작은 수보다 작아지는 문제(예 : $$ 0.5^{1000} \approx 10^{-301} $$)도 피함 |
| 앞의 $$ - $$ | 최대화 → 최소화 | likelihood를 최대화하는 문제를 loss를 최소화하는 문제로 바꿈 |
| $$ \frac{1}{N} $$ | 평균 | 최솟값의 위치는 바뀌지 않지만, loss의 크기가 데이터나 batch의 개수에 따라 달라지지 않게 함 |

<br>

- 이 관계를 한 그림으로 그리면 다음과 같습니다. 뿌리는 하나(NLL)이고, 레이블 분포의 가정에 따라 가지가 갈라지며, 가지 끝에 익숙한 loss들이 달립니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/mle/mle_nll_tree.png" alt="Drawing" style="width: 900px;"/></center>
<br>

- 처음 딥러닝을 배울 때는 BCE, CE, MSE, MAE를 서로 다른 네 개의 loss로 외우지만, 실제로는 **같은 식에 서로 다른 분포를 넣은 결과**입니다. 새로운 문제를 만났을 때도 loss를 새로 고안하기보다 "이 레이블은 어떤 분포를 따른다고 보는 것이 자연스러운가" 를 먼저 생각하면 됩니다. 예를 들어 레이블이 개수(0, 1, 2, ...)라면 Poisson 분포를 가정할 수 있고, 그 NLL이 그대로 loss가 됩니다.

<br>

- 이 식을 놓고 보면 사람이 정할 것은 두 가지뿐입니다.
    - **네트워크 구조 $$ f_\mathbf{w} $$** : 입력에서 분포의 파라미터를 어떻게 계산할 지
    - **레이블 분포 $$ p $$** : 레이블이 어떤 분포를 따른다고 가정할 지
- 두 가지가 정해지면 loss는 자동으로 정해지고, 학습은 이 식을 최소화하는 $$ \mathbf{w} $$ 를 찾는 일입니다.

<br>

- 이 식은 생성 모델에서도 모양을 바꾸지 않습니다.
    - **조건 없는 생성(prior)** 에서는 입력이 없고 데이터 자체가 "레이블" 입니다. 목적함수는 $$ -\frac{1}{N} \sum_n \log p_\theta(\mathbf{x}_n) $$, 즉 데이터의 likelihood를 최대화하는 같은 MLE입니다.
    - **조건부 생성(posterior, 2편)** 에서는 조건 $$ \mathbf{c}_n $$ 이 입력 자리에, 생성할 영상 $$ \mathbf{x}_n $$ 이 레이블 자리에 들어가 $$ -\frac{1}{N} \sum_n \log p_\theta(\mathbf{x}_n \mid \mathbf{c}_n) $$ 이 됩니다. 이 절의 식과 글자만 다릅니다.
- 차이는 하나입니다. 3.5절에서 본 것처럼 영상의 분포는 식 한 줄로 쓸 수 없어서, $$ \log p_\theta(\mathbf{x}) $$ 를 **직접 계산할 수가 없습니다.** 그래서 5장의 VAE와 7장의 diffusion은 이 값 대신 계산할 수 있는 **하한(ELBO)** 을 최대화합니다. 이 시리즈 전체가 결국 이 절의 식 하나를 어떻게든 최적화하려는 이야기라고 볼 수 있습니다.

<br>

## **4. 이미지 생성이란 무엇인가 : manifold와 AutoEncoder**

<br>

- 5장의 VAE는 "latent variable $$ \mathbf{z} $$ 를 뽑고, decoder가 $$ \mathbf{z} $$ 를 이미지로 바꾼다" 는 구조입니다. 이 구조가 왜 자연스러운 지 이해하려면 먼저 세 가지 질문에 답해야 합니다.
    - 이미지를 수학적으로는 무엇으로 볼 것인가 (4.1절)
    - 실제 이미지들은 그 공간 안에 어떻게 놓여 있는가 (4.2절)
    - 이미지를 몇 개의 숫자 $$ \mathbf{z} $$ 로 요약하는 방법은 무엇인가 (4.3절 ~ 4.5절)
- 그리고 마지막 4.6절에서 "요약하는 방법만으로는 생성이 되지 않는다" 는 것을 확인하고 VAE로 넘어갑니다.

<br>

- 이 장의 실험은 모두 `scikit-learn`에 들어 있는 손글씨 숫자 데이터(8 × 8 흑백, 1,797장)와 3차원 swiss roll 점 데이터로 직접 돌렸습니다. 크기가 작아서 CPU로 몇 분이면 끝나고, 같은 코드로 누구나 같은 숫자를 다시 얻을 수 있습니다. 손글씨 숫자는 학습 1,347장, 테스트 450장으로 나누고 화소 값은 0 ~ 1로 맞췄습니다.

<br>

### **4.1. 이미지는 고차원 공간의 한 점**

<br>

- 이미지는 화소 값을 늘어놓은 표입니다. 이 표를 한 줄로 펼치면 벡터가 되고, 벡터는 공간의 한 점입니다.

<br>

- $$ \mathbf{x} = \operatorname{vec}(I) \in [0, 1]^{D}, \qquad D = H \times W \times C \tag{4.1} $$

<br>

- 손글씨 숫자는 $$ 8 \times 8 \times 1 $$ 이므로 64차원 공간의 점이고, 12장 예제 1의 전방 카메라 영상은 $$ 64 \times 128 \times 3 $$ 이므로 24,576차원 공간의 점입니다. 화소 하나가 축 하나이고, 화소 값이 그 축 위의 좌표입니다.
- 이 공간이 얼마나 넓은 지 숫자로 보면 다음과 같습니다.
    - 손글씨 숫자 데이터는 화소 하나가 17단계(0 ~ 16) 값을 가지므로 가능한 이미지는 $$ 17^{64} \approx 10^{79} $$ 가지입니다.
    - 8비트 $$ 64 \times 128 \times 3 $$ 영상은 $$ 256^{24576} \approx 10^{59185} $$ 가지입니다. 관측 가능한 우주의 원자 수가 대략 $$ 10^{80} $$ 개로 알려져 있으니 비교 자체가 의미 없는 크기입니다.
- 이미지 생성은 이 거대한 공간에서 **점 하나를 고르는 일**입니다. 1장의 표현을 빌리면, 데이터 분포 $$ p_{\text{data}}(\mathbf{x}) $$ 가 높은 곳에서 점을 뽑는 일입니다.

<br>

- 그러면 아무 점이나 골라 보면 어떨까요? 아래 그림의 가운데는 64차원 공간에서 각 좌표를 0 ~ 1 사이에서 균등하게 뽑은 점 16개를 이미지로 그린 것입니다. 왼쪽의 실제 숫자와 달리 전부 의미 없는 얼룩입니다. 몇 번을 다시 뽑아도 숫자처럼 보이는 것은 사실상 나오지 않습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ae/ae_points.png" alt="Drawing" style="width: 900px;"/></center>
<br>

- 오른쪽 그래프는 두 집합에 PCA(4.3절)를 적용해서, 주성분을 몇 개 쓰면 전체 분산의 몇 %를 설명하는 지 그린 것입니다.
    - 손글씨 숫자는 64개 방향 중 **21개**만으로 분산의 90%를 설명합니다. 데이터가 64차원 공간을 골고루 채우지 않고 일부 방향으로만 퍼져 있다는 뜻입니다.
    - 무작위 점은 90%를 설명하는 데 **55개**가 필요합니다. 모든 방향으로 고르게 퍼져 있어서 줄일 방향이 거의 없습니다. 이론적으로는 64개가 모두 같은 몫을 가져야 하고, 55가 64보다 작은 것은 표본이 1,347개로 유한하기 때문입니다.
- PCA는 직선 방향(평면)만 볼 수 있으므로 21은 상한에 가깝습니다. 휘어진 구조까지 고려하면 실제 데이터가 차지하는 차원은 더 작을 수 있고, 이것을 다음 절에서 다룹니다.

<br>

### **4.2. manifold : 데이터가 모여 사는 얇은 곡면**

<br>

- 의미 있는 이미지들은 고차원 공간에 흩뿌려져 있지 않고 **훨씬 낮은 차원의 곡면 근처에 모여 있다**고 봅니다. 이 곡면을 `manifold`라고 합니다. 정확한 수학적 정의는 "어느 한 점 근처만 확대해 보면 평평한 낮은 차원 공간처럼 보이는 집합" 입니다.
- 자율주행으로 비유하면 이렇습니다. 차량의 위치는 3차원 좌표 $$ (x, y, z) $$ 로 표현하지만, 실제 차량은 3차원 공간을 자유롭게 떠다니지 않고 **도로라는 얇은 면 위에서만** 움직입니다. 도로망 전체는 언덕과 고가도로 때문에 휘어 있지만, 어느 한 지점 주변만 보면 평평한 2차원 면입니다. 그래서 차량의 위치는 "도로 위 어느 지점인가" 를 나타내는 적은 수의 좌표로 충분히 표현됩니다.
- 이미지도 마찬가지입니다. 숫자 "4" 를 쓰는 방법은 기울기, 획의 굵기, 위쪽이 열렸는지 닫혔는지 같은 몇 가지 요인으로 대부분 설명됩니다. 64개 화소를 독립적으로 바꿀 자유가 있어도 실제 "4" 들은 이 몇 가지 요인이 만드는 곡면 위에만 놓입니다.

<br>

- manifold에 대해 기억해 둘 성질은 세 가지입니다.
    - **종류마다 다른 manifold가 있습니다.** 전방 카메라 영상, IPM BEV 영상(13장), 손으로 그린 스케치는 각자 다른 곡면을 이룹니다. 같은 manifold 위의 이미지끼리는 서로 닮았습니다.
    - **공간의 대부분은 비어 있습니다.** manifold 밖의 점은 4.1절의 무작위 점처럼 아무 의미가 없는 이미지입니다.
    - **의미의 거리는 manifold를 따라 재야 합니다.** 픽셀 공간에서 직선 거리(유클리드 거리)가 가깝다고 의미가 가까운 것이 아닙니다.

<br>

- 세 번째 성질을 실험으로 확인해 보겠습니다. 아래 그림의 왼쪽은 테스트 영상의 숫자 1이고, 가운데는 이 영상을 오른쪽으로 한 칸 옮긴 것, 오른쪽은 학습 데이터 중에서 1이 아닌 숫자 가운데 왼쪽 영상과 유클리드 거리가 가장 가까운 영상(숫자 8)입니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ae/ae_euclid.png" alt="Drawing" style="width: 650px;"/></center>
<br>

- 사람이 보기에 가운데는 왼쪽과 **같은 1** 이고, 오른쪽은 **다른 숫자** 입니다. 그런데 유클리드 거리는 가운데가 3.20, 오른쪽이 1.23으로 다른 숫자 쪽이 2.6배 가깝습니다. 한 칸 옮기면 획이 있던 화소와 없던 화소가 통째로 뒤바뀌기 때문입니다.
- 이 그림은 비율이 가장 큰 경우를 고른 것입니다. 하지만 예외적인 경우가 아닙니다. 테스트 450장 **모두**에서 같은 결과가 나왔습니다. 한 칸 옮긴 자기 자신이, 학습 데이터 속 가장 가까운 다른 숫자보다 유클리드 거리로 더 멉니다.
- 즉 픽셀 공간의 거리는 "얼마나 같은 숫자인가" 를 거의 반영하지 못합니다. 의미가 가까운 이미지는 manifold 위에서 가까운 이미지이고, 그 거리를 재려면 manifold 위의 좌표가 필요합니다. 그 좌표를 찾는 방법이 PCA와 AutoEncoder입니다.

<br>

- 이 관점은 diffusion을 이해할 때도 그대로 쓰입니다. 6장의 forward process는 manifold 위의 이미지에 노이즈를 더해 점점 manifold 밖으로 밀어내는 과정이고, 생성은 그 반대로 아무 의미 없는 노이즈 점을 조금씩 manifold 위로 끌어오는 과정으로 볼 수 있습니다.

<br>

### **4.3. PCA : 가장 단순한 manifold 찾기**

<br>

- `PCA(Principal Component Analysis)`는 데이터가 가장 넓게 퍼진 방향들을 찾고, 그 방향들이 만드는 **평평한 부분 공간(평면)** 을 manifold로 삼는 방법입니다. manifold가 휘지 않았다고 가정하는 가장 단순한 경우입니다.
- 데이터의 평균을 $$ \boldsymbol{\mu} $$, 공분산 행렬의 고유벡터 중 고유값이 큰 순서로 $$ k $$ 개를 열로 모은 행렬을 $$ U_k \in \mathbb{R}^{D \times k} $$ 라고 하면, 압축과 복원은 다음과 같습니다.

<br>

- $$ \mathbf{z} = U_k^{T}(\mathbf{x} - \boldsymbol{\mu}) \in \mathbb{R}^{k} \tag{4.2} $$

<br>

- $$ \hat{\mathbf{x}} = \boldsymbol{\mu} + U_k \, \mathbf{z} \tag{4.3} $$

<br>

- 식 (4.2)는 데이터를 평면 위로 **정사영** 했을 때 평면 위의 좌표이고, 식 (4.3)은 그 좌표를 원래 $$ D $$ 차원 공간의 점으로 되돌린 것입니다. $$ U_k $$ 의 열은 서로 수직이고 길이가 1이라서($$ U_k^T U_k = I $$) 복원은 압축에 쓴 행렬을 전치하기만 하면 됩니다.
- PCA는 "분산이 큰 방향 찾기" 로 소개되지만, 같은 문제를 **복원 오차를 최소로 하는 평면 찾기** 로 쓸 수도 있습니다. 둘은 같은 답을 줍니다.

<br>

- $$ U_k^{*} = \arg \min_{U^T U=I} \; \sum_{n} \left\| (\mathbf{x}_n - \boldsymbol{\mu}) - U U^{T}(\mathbf{x}_n - \boldsymbol{\mu}) \right\|^2 \tag{4.4} $$

<br>

- 식 (4.4)의 형태를 보면 PCA를 신경망으로 바꿔 쓸 수 있습니다. 입력 $$ D $$ 개 → 가운데 $$ k $$ 개 → 출력 $$ D $$ 개인 신경망을 activation 없이(선형으로) 만들고, **입력 자신을 정답으로 두고** MSE로 학습하면 됩니다.

<br>

- $$ \mathbf{z} = W_e \mathbf{x} + \mathbf{b}_e, \qquad \hat{\mathbf{x}} = W_d \mathbf{z} + \mathbf{b}_d, \qquad \mathcal{L} = \frac{1}{N} \sum_n \left\| \mathbf{x}_n - \hat{\mathbf{x}}_n \right\|^2 \tag{4.5} $$

<br>

- 앞 부분 $$ W_e $$ 를 `encoder`(압축), 뒷 부분 $$ W_d $$ 를 `decoder`(복원)라고 부릅니다. 3.3절의 관점으로 보면 MSE를 쓴다는 것은 "$$ \mathbf{x} $$ 가 평균 $$ \hat{\mathbf{x}} $$ 인 가우시안을 따른다" 고 가정한 MLE입니다. 정답이 입력 자신이라는 점만 다릅니다.

<br>

- 그렇다면 이 선형 신경망은 정말 PCA와 같은 답을 찾을까요? 손글씨 숫자를 $$ k = 2 $$ 차원으로 압축해서 비교했습니다. 선형 신경망은 Adam으로 20,000 step 학습했습니다.

<br>

| 비교 항목 | PCA | 선형 AE | 해석 |
| --- | --- | --- | --- |
| 테스트 복원 MSE | 0.05302 | 0.05312 | 사실상 같음 |
| 두 평면 사이의 각도 (principal angle) | – | 1.4°, 0.8° | 거의 같은 평면 |
| decoder 열의 길이 | 1, 1 | 3.68, 3.76 | 단위 벡터가 아님 |
| encoder 행렬 = decoder 행렬의 전치? | 그렇다 | 아니다 (상대 차이 93%) | 서로 다른 행렬 |
| $$ W_e W_d $$ | $$ I $$ | $$ \approx I $$ | 압축 후 복원하면 제자리 |

<br>

- 정리하면 선형 AE는 PCA와 **같은 평면**을 찾지만, 그 평면 위에 놓는 **좌표축은 다릅니다.** 아래 그림에서 위쪽 두 장은 PCA의 주성분 2개, 아래쪽 두 장은 선형 AE decoder의 두 열을 8 × 8로 그린 것입니다(빨강 = 양수, 파랑 = 음수). 모양은 달라도 두 쌍이 펼치는 평면은 1° 남짓 차이로 같습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ae/ae_pca_vs_linear.png" alt="Drawing" style="width: 420px;"/></center>
<br>

- 이유는 간단합니다. 역행렬이 있는 아무 $$ 2 \times 2 $$ 행렬 $$ A $$ 에 대해 decoder를 $$ W_d A $$, encoder를 $$ A^{-1} W_e $$ 로 바꿔도 $$ W_d A \, A^{-1} W_e = W_d W_e $$ 이므로 출력은 똑같습니다. MSE는 출력만 보기 때문에 이 많은 답들을 구분하지 못합니다. PCA는 여기에 "축끼리 수직이고 길이가 1, 분산이 큰 순서" 라는 조건을 **추가로** 걸어서 답을 하나로 정한 것입니다.
- 이 사실은 뒤에서 중요하게 쓰입니다. **복원 loss만으로는 latent 좌표계가 어떻게 생길 지 정해지지 않습니다.** 4.5절과 4.6절에서 비선형 AE에서도 같은 일이 일어나는 것을 보게 됩니다.

<br>

### **4.4. AutoEncoder : 휘어진 manifold와 latent variable**

<br>

- 선형 신경망은 평면밖에 찾지 못합니다. 실제 이미지의 manifold는 휘어 있으므로 encoder와 decoder에 층을 더 쌓고 **비선형 activation** 을 넣습니다. 이것이 `AutoEncoder(AE)` 입니다. 입력을 자기 자신(auto)으로 인코딩했다가 다시 디코딩한다는 뜻의 이름입니다.

<br>

- $$ \mathbf{z} = E_\phi(\mathbf{x}), \qquad \hat{\mathbf{x}} = D_\theta(\mathbf{z}), \qquad \mathcal{L}(\phi, \theta) = \frac{1}{N} \sum_n \left\| \mathbf{x}_n - D_\theta \! \left( E_\phi(\mathbf{x}_n) \right) \right\|^2 \tag{4.6} $$

<br>

- 가운데 층의 크기 $$ k $$ 를 입력 차원 $$ D $$ 보다 훨씬 작게 두는 것이 핵심입니다. 이 좁은 통로를 `bottleneck` 이라고 부릅니다. 통로가 넓으면 네트워크는 입력을 그대로 복사하는 것만 배워도 loss가 0이 되므로 아무것도 요약하지 않습니다. 통로가 좁아야 이미지를 결정하는 핵심 요인만 남기도록 강제됩니다.
- encoder의 출력 $$ \mathbf{z} $$ 를 `latent variable`(잠재 변수)이라고 부릅니다. 이미지를 결정하는 요인(획의 굵기, 기울기, 색, 물체의 모양 등)을 숫자로 담은 벡터이고, 4.2절의 표현으로는 **manifold 위의 좌표**입니다.
    - "latent(숨은)" 라는 이름은 우리가 이 값을 직접 관측하지 못한다는 뜻입니다. 3.1절에서 본 "관측한 것은 왼쪽, 숨은 원인은 오른쪽" 이라는 likelihood의 읽는 방식으로 보면, VAE의 $$ p_\theta(\mathbf{x} \mid \mathbf{z}) $$ 에서 $$ \mathbf{z} $$ 는 숨은 원인 자리에 놓입니다.

<br>

- AE에서 encoder와 decoder 중 누가 주인공인가 하는 질문에는 목적에 따라 답이 달라집니다.
    - **압축과 표현 학습**이 목적이라면 encoder가 주인공입니다. 학습이 끝나면 encoder만 떼어 내어 $$ \mathbf{z} $$ 를 특징 벡터로 씁니다.
    - **생성**이 목적이라면 decoder가 주인공입니다. 새로운 $$ \mathbf{z} $$ 를 넣어 새로운 이미지를 만드는 것은 decoder입니다. VAE와 diffusion이 학습하려는 것도 결국 이쪽입니다. 특히 diffusion은 encoder에 해당하는 forward process(6장)를 **학습하지 않고 고정된 노이즈 추가로 정해 두고**, decoder에 해당하는 역방향만 학습합니다.

<br>

- 손글씨 숫자로 PCA와 AE를 비교했습니다. 두 방법 모두 64차원을 2차원으로 줄입니다.
    - **AE 구조 :** encoder 64 → 256 → 128 → 2, decoder 2 → 128 → 256 → 64. ReLU를 쓰고, 출력에는 화소 범위에 맞춰 sigmoid를 씁니다.
    - **학습 :** MSE loss, Adam, 30,000 step.
- 아래 그림은 테스트 450장을 각각의 2차원 좌표에 그 영상의 정답 숫자로 찍은 것입니다. 학습에는 정답 숫자를 전혀 쓰지 않았고, 그림을 그릴 때만 표시했습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ae/ae_latent2d.png" alt="Drawing" style="width: 900px;"/></center>
<br>

| 2차원으로 줄였을 때 | PCA | AE |
| --- | --- | --- |
| 테스트 복원 MSE | 0.0530 | **0.0442** |
| 2차원 좌표만으로 숫자 맞히기 (5-NN 정확도) | 61.8% | **83.3%** |

<br>

- 같은 2개의 숫자로 요약해도 AE가 복원을 17% 더 잘하고, 같은 숫자끼리 더 잘 모입니다. 5-NN 정확도는 테스트 영상마다 2차원 좌표에서 가장 가까운 학습 영상 5개를 찾아 다수결로 숫자를 맞힌 비율입니다. 같은 숫자가 가까이 모여 있을수록 높습니다.
- PCA 그림에서는 2, 3, 7, 8, 5, 9 같은 숫자들이 가운데에서 서로 겹칩니다. 평면 하나로는 이 숫자들을 떼어 놓을 수 없기 때문입니다. AE 그림에서는 0, 1, 2, 4, 6이 각자 뚜렷한 덩어리를 이룹니다.
- 그림 아래에 적은 것처럼 **축이 무엇을 뜻하는 지는 우리가 정하지 않았습니다.** 학습이 끝난 뒤 좌표를 바꿔 가며 decoder 출력을 보고 "이 방향은 기울기, 저 방향은 굵기" 처럼 해석할 수 있을 뿐입니다(4.6절 그림). 다시 학습하면 덩어리의 배치와 방향이 전부 바뀔 수 있습니다.

<br>

### **4.5. 3차원 → 2차원 : swiss roll로 보는 PCA와 AE**

<br>

- 64차원은 눈으로 볼 수 없으니, manifold가 휘어 있다는 것이 어떤 차이를 만드는 지 3차원 예제로 직접 확인해 보겠습니다. `swiss roll`은 2차원 띠를 돌돌 말아 3차원에 놓은 점 데이터입니다. 띠 위의 위치는 두 숫자(말린 방향의 위치 $$ t $$ 와 띠의 폭 방향 위치)로 정해지므로 진짜 차원은 2입니다.
- 점 3,000개(학습 2,100 / 테스트 900)를 만들고, 띠에 약간의 두께(노이즈 표준편차 0.3)를 주었습니다. PCA와 AE 모두 3차원 → 2차원 → 3차원으로 복원합니다.
    - **AE 구조 :** encoder 3 → 128 → 128 → 2, decoder는 그 반대이고 activation은 ReLU입니다.
    - **학습 :** Adam, 40,000 step.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ae/ae_swissroll.png" alt="Drawing" style="width: 900px;"/></center>
<br>

- 위쪽 줄은 테스트 점과 각 방법으로 복원한 점입니다. 색은 띠를 따라 잰 위치 $$ t $$ 입니다.
    - **PCA**는 모든 점을 하나의 평면 위로 사영합니다. 말린 띠의 안쪽 층과 바깥쪽 층이 같은 평면 위의 가까운 점으로 뭉개지고, 평균 제곱 오차는 43.1입니다.
    - **AE**는 휘어진 띠 모양을 거의 그대로 되살리고, 평균 제곱 오차는 1.88로 PCA의 약 1/23입니다. 데이터 자체에 두께(노이즈)가 있으므로 0이 될 수는 없습니다.
- 아래쪽 줄은 2차원 좌표 자체입니다. "좌표로 $$ t $$ 복원 $$ R^2 $$" 는 학습 점들의 2차원 좌표에서 이웃 10개의 평균으로 테스트 점의 $$ t $$ 를 맞힌 정도입니다. 1이면 완벽히 맞힌 것이고, 0이면 평균값을 찍는 것과 같습니다.
    - **PCA 0.55 :** 서로 다른 층의 점이 같은 좌표로 겹쳐서 띠 위의 위치 정보가 상당 부분 사라집니다.
    - **AE 0.89 :** 2차원 좌표만 보고도 띠 위의 위치를 대부분 되찾을 수 있습니다.

<br>

- 다만 AE의 latent 그림을 자세히 보면 띠를 깔끔한 직사각형으로 **펼친 것이 아닙니다.** 여러 조각으로 접히고 끊어진 채 놓여 있고, 덩어리 사이에는 빈 곳이 있습니다. 복원만 잘 되면 loss가 작아지므로, latent가 보기 좋은 모양일 이유가 없습니다. 4.3절에서 본 "복원 loss는 좌표계를 정해 주지 않는다" 와 같은 이야기입니다.
- 이 점이 바로 다음 절의 문제로 이어집니다.

<br>

### **4.6. AE의 decoder로 바로 생성할 수 없는 이유**

<br>

- AE가 manifold의 좌표를 배웠다면, 생성은 쉬워 보입니다. latent 공간에서 새로운 $$ \mathbf{z} $$ 를 하나 골라 decoder에 넣으면 manifold 위의 새로운 이미지가 나올 것 같습니다. 문제는 **$$ \mathbf{z} $$ 를 어디서 골라야 하는가** 입니다.
- 4.4절의 AE로 실험했습니다. 학습 데이터의 latent가 차지하는 사각형 범위에 12 × 12 격자를 깔고, 각 격자점을 decoder에 넣었습니다.
    - 격자점 중 학습 데이터의 latent에서 먼 점은 주황 테두리로 표시했습니다. 기준은 "가장 가까운 학습 latent까지의 거리가, 학습 latent끼리의 이웃 간격(95번째 백분위수)의 3배를 넘는 점" 입니다. 144개 중 41개입니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ae/ae_latent_grid.png" alt="Drawing" style="width: 900px;"/></center>
<br>

- 오른쪽에서 4.4절의 "축의 의미는 나중에 해석할 뿐" 이라는 말을 직접 볼 수 있습니다. 왼쪽에는 4가, 가운데 위쪽에는 6과 1이, 가운데 아래쪽에는 0, 7, 8, 2, 3이 놓이고, 이웃한 칸끼리는 모양이 조금씩만 바뀝니다. 어느 숫자가 어디에 놓일 지는 학습이 정한 것입니다.
- 생성 관점에서 중요한 것은 테두리 색에 따른 차이입니다. decoder 출력이 실제 데이터와 얼마나 닮았는 지를 "가장 가까운 학습 영상까지의 유클리드 거리" 로 재면 다음과 같습니다.

<br>

| decoder에 넣은 z | 가장 가까운 학습 영상까지의 평균 거리 |
| --- | --- |
| 데이터 근처 격자점 (103개) | 0.93 |
| 데이터에서 먼 격자점 (41개) | **1.64** |
| (참고) 실제 테스트 영상 450장 | 1.08 |

<br>

- 데이터 근처에서 뽑은 $$ \mathbf{z} $$ 는 실제 테스트 영상과 비슷한 수준(0.93 vs 1.08)으로 학습 데이터를 닮은 이미지를 만듭니다. 데이터에서 먼 $$ \mathbf{z} $$ 는 그보다 1.5배 이상 먼, 즉 **decoder가 본 적 없는 영역에서 꾸며낸 이미지**를 만듭니다. 그림 오른쪽 위의 뭉개진 획들이 그 예입니다.
- 그런데 우리는 "데이터 근처" 가 어디인 지 학습 데이터의 latent를 전부 들고 있어야만 알 수 있습니다. latent의 분포 $$ p(\mathbf{z}) $$ 가 식으로 주어지지 않았고, 4.5절에서 본 것처럼 모양도 제멋대로입니다. 그래서 **새로운 $$ \mathbf{z} $$ 를 뽑을 분포가 없습니다.**

<br>

- 그래도 latent 공간이 픽셀 공간보다 manifold에 가깝다는 것은 분명합니다. 같은 숫자 두 장 사이를 직선으로 잇는 실험으로 확인할 수 있습니다.
    - **픽셀 공간에서 직선 보간 :** $$ (1 - t) \, \mathbf{x}_a + t \, \mathbf{x}_b $$ 를 그립니다.
    - **latent 공간에서 직선 보간 :** $$ D_\theta \big((1 - t) \, \mathbf{z}_a + t \, \mathbf{z}_b \big) $$ 를 그립니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ae/ae_interp.png" alt="Drawing" style="width: 800px;"/></center>
<br>

- 위 그림의 두 "0" 은 미리 정한 규칙으로 골랐습니다. AE 복원 오차가 중앙값보다 작은 테스트 영상의 "0" 들 가운데, 서로 픽셀 거리가 가장 먼 쌍입니다.
    - 픽셀 보간은 두 영상을 반투명하게 겹친 것이라서, 가운데에서는 두 0의 획이 어긋나게 겹쳐 회색으로 번진 두꺼운 고리가 됩니다.
    - latent 보간은 굵기와 폭이 조금씩 바뀌는 한 겹의 0을 유지합니다.
- 한 쌍만으로는 우연일 수 있으므로 같은 규칙을 모든 숫자에 적용했습니다. 같은 숫자끼리 만들 수 있는 2,729쌍 전체에서 중간 지점($$ t = 0.5 $$)의 영상을 비교했습니다.
    - 가장 가까운 학습 영상까지의 평균 거리는 픽셀 보간 0.91, latent 보간 0.76입니다.
    - latent 보간이 더 가까운 쌍이 전체의 85.3%입니다.
    - 다만 latent 행의 양 끝은 원본이 아니라 AE 복원 결과라서 약간 흐릿하다는 점은 감안해야 합니다.

<br>

- 정리하면 AE는 manifold 위의 **좌표**는 주지만, 그 좌표들이 어떻게 분포하는 지는 주지 않습니다. 생성에 필요한 것은 둘 다입니다.
    - **좌표 → 이미지 :** decoder가 맡습니다. AE도 이것은 할 수 있습니다.
    - **좌표를 어디서 뽑을 것인가 :** 분포 $$ p(\mathbf{z}) $$ 가 필요합니다. AE에는 이것이 없습니다.
- 그러면 latent의 분포를 처음부터 $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 처럼 뽑기 쉬운 모양으로 **정해 두고**, encoder가 그 모양에 맞는 $$ \mathbf{z} $$ 를 내도록 함께 학습하면 됩니다. 그러면 생성할 때 $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 에서 뽑기만 하면 decoder가 아는 영역이 보장됩니다. 이것이 다음 장의 `VAE` 입니다.

<br>

## **5. VAE : latent variable과 ELBO**

<br>

- 이 장의 수식 전개는 diffusion에서 **변수 이름만 바꿔서 그대로 다시 사용**합니다. 그래서 VAE를 diffusion의 1-step 버전이라고 생각하고 읽으시면 좋습니다.

<br>

- 논문 설명 영상 : Auto-Encoding Variational Bayes

<br>
<center><iframe src="https://www.youtube.com/embed/3ksG4gsQiSw" title="Auto-Encoding Variational Bayes" width="800" height="450" style="border:0; max-width:100%;" allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen loading="lazy"></iframe></center>
<br>

### **5.1. AE와 VAE : 생김새는 같고 목적은 반대**

<br>

- VAE(Variational AutoEncoder)는 이름처럼 AE와 똑같이 생겼습니다. 입력 → encoder → 좁은 $$ \mathbf{z} $$ → decoder → 출력. 그림만 보면 둘을 구분할 수 없습니다. 하지만 **무엇을 얻으려고 학습하는가** 는 정반대입니다.

<br>

|  | AE | VAE |
| --- | --- | --- |
| 목적 | 잘 **압축**하기 | 잘 **생성**하기 |
| 학습이 끝나면 쓰는 쪽 | encoder (특징 추출) | decoder (생성기) |
| 다른 한 쪽이 있는 이유 | decoder는 encoder를 학습시키기 위한 채점자 | encoder는 decoder를 학습시키기 위한 도우미 |
| 생성할 때 $$ \mathbf{z} $$ 를 얻는 곳 | (생성 용도가 아님, 4.6절) | $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 에서 뽑음 |

<br>

- **AE에서 decoder가 필요한 이유 :** encoder가 내놓은 $$ \mathbf{z} $$ 가 좋은 요약인지 판단할 정답이 없습니다. 그래서 decoder로 다시 복원해 보고, 원래 입력과 비교해서 "정보를 잃지 않았는가" 를 채점합니다. decoder는 encoder를 학습시키기 위해 존재합니다.
- **VAE에서 encoder가 필요한 이유 :** decoder는 "$$ \mathbf{z} $$ 가 이것이면 이미지는 이렇다" 를 배워야 합니다. 그런데 학습 이미지 $$ \mathbf{x} $$ 마다 어떤 $$ \mathbf{z} $$ 에서 나왔는 지는 아무도 알려주지 않습니다. 그래서 encoder가 "이 이미지는 대략 이 근처의 $$ \mathbf{z} $$ 에서 나왔을 것" 이라고 짝을 지어 줍니다. 이 짝으로 decoder를 학습하고, 생성할 때는 encoder를 쓰지 않습니다. 5.4절에서 이 짝짓기가 왜 필요한 지 수식으로 다시 봅니다.

<br>

- 이 관점은 diffusion까지 그대로 이어집니다. diffusion에서 encoder 역할은 노이즈를 더하는 forward process(6장)가 맡는데, 이것은 학습하지 않는 고정된 과정입니다. "decoder를 학습시키기 위한 도우미" 라는 역할만 남고 학습할 필요조차 없어진 셈입니다.
- 다만 예외도 있습니다. 2편 이후의 latent diffusion은 미리 학습한 VAE의 encoder로 영상을 작은 latent로 압축한 뒤 그 공간에서 생성합니다. 이때는 VAE를 압축기로 쓰는 것이므로 encoder도 함께 남습니다. 4편의 360도 예제도 이 방식입니다.

<br>

### **5.2. 이미지를 확률 변수로 보기**

<br>

- 생성 모델은 이미지를 **확률 변수**로 봅니다. 우리가 가진 이미지들은 모두 어떤 분포 $$ p_{\text{data}} $$ 에서 뽑힌 표본이라는 관점입니다.

<br>

- $$ \mathbf{x}^{(1)}, \mathbf{x}^{(2)}, \ldots, \mathbf{x}^{(N)} \sim p_{\text{data}}(\mathbf{x}) \tag{5.1} $$

<br>

- 처음에는 어색할 수 있지만 데이터 수집을 떠올리면 자연스럽습니다. 같은 교차로에서 같은 차량, 같은 카메라로 매일 같은 시각에 찍어도 똑같은 영상은 한 장도 나오지 않습니다. 날씨와 햇빛, 지나가는 차와 보행자, 신호 상태, 센서 노이즈가 매번 달라지기 때문입니다. 이렇게 "찍을 때마다 달라지는 것" 이 무작위성이고, 그 무작위성이 어떤 모양인 지를 담은 것이 $$ p_{\text{data}} $$ 입니다.
- 이 관점에서 데이터셋은 $$ p_{\text{data}} $$ 에서 뽑힌 표본 $$ N $$ 개이고, 새 이미지를 만드는 일은 **같은 분포에서 표본을 하나 더 뽑는 일**입니다. 그렇게 뽑은 이미지는 "그 카메라가 실제로 찍었을 수도 있는 장면" 이 됩니다. 그래서 $$ p_{\text{data}} $$ 를 알아내기만 하면 원하는 만큼 이미지를 생성할 수 있습니다.
- 4장의 manifold와 연결하면, $$ p_{\text{data}} $$ 는 manifold 위에서만 0이 아닌 값을 갖고 나머지 대부분의 공간에서는 0에 가까운 분포입니다.

<br>

### **5.3. $$ p_{\text{data}} $$ 를 직접 구할 수 없는 이유**

<br>

- $$ p_{\text{data}} $$ 를 추정하는 가장 직접적인 방법 두 가지를 손글씨 숫자로 시도해 보겠습니다. 하나는 모양을 가정하지 않는 **히스토그램**, 다른 하나는 모양을 가정하는 **가우시안**입니다. 둘 다 실패하는 이유를 보면 VAE가 왜 그런 모양인 지가 드러납니다.

<br>

#### **히스토그램 : 차원의 저주**

<br>

- 히스토그램은 공간을 칸으로 나누고, 각 칸에 떨어진 데이터의 비율로 밀도를 추정합니다. 칸 하나의 한 변을 $$ \Delta $$ 라고 하면 다음과 같습니다.

<br>

- $$ \hat{p}(\mathbf{x}) = \frac{\left( \mathbf{x} \text{ 가 속한 칸에 떨어진 학습 데이터 수} \right)}{N \, \Delta^{D}} \tag{5.2} $$

<br>

- 축마다 $$ M $$ 칸으로 나누면 칸의 개수는 $$ M^{D} $$ 입니다. 차원이 하나 늘 때마다 칸이 $$ M $$ 배로 늘어나므로, 칸마다 데이터가 몇 개씩 들어가게 하려면 **필요한 데이터 수도 차원에 대해 지수적으로** 늘어납니다. 이것이 `차원의 저주(curse of dimensionality)` 입니다.
- 직접 확인했습니다. 학습 영상 1,347장을 PCA로 $$ d $$ 차원까지 줄이고, 축마다 10칸짜리 히스토그램을 만들었습니다. 그리고 테스트 영상 450장 중에서 "학습 데이터가 하나도 없는 칸" 에 떨어지는 비율을 쟀습니다. 이런 칸에서는 식 (5.2)가 0이므로, 그 테스트 영상은 "일어날 수 없는 이미지" 로 판정됩니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ae/vae_hist_curse.png" alt="Drawing" style="width: 720px;"/></center>
<br>

- 3차원(1,000칸)까지는 대부분 맞지만 4차원에서 41%, 6차원에서 88%, 10차원에서는 99.6%의 테스트 영상이 빈 칸에 떨어집니다. 10차원에서 학습 데이터가 차지한 칸은 $$ 10^{10} $$ 개 중 1,344개뿐이라서, 학습 영상 거의 모두가 각자 혼자 칸 하나를 차지합니다. 이런 히스토그램은 학습 데이터를 외운 것일 뿐 분포가 아닙니다.
- 원래 차원으로 가면 손글씨 숫자는 $$ 10^{64} $$ 칸, 64 × 128 × 3 영상은 $$ 10^{24576} $$ 칸입니다. 인터넷의 모든 사진을 모아도 칸 대부분은 비어 있습니다. 히스토그램처럼 **아무 가정도 하지 않는 방법은 고차원에서 쓸 수 없습니다.**

<br>

#### **가우시안 : 가정이 너무 단순하다**

<br>

- 그러면 반대로 분포의 모양을 정해 두고 파라미터만 추정하면 어떨까요? 가장 먼저 떠오르는 것은 가우시안입니다. 3장에서 본 MLE를 그대로 적용하면 평균과 공분산은 데이터의 평균과 공분산이 됩니다.

<br>

- $$ p_{\text{data}}(\mathbf{x}) \approx \mathcal{N}(\mathbf{x}; \, \boldsymbol{\mu}, \Sigma) \tag{5.3} $$

<br>

- $$ \boldsymbol{\mu} = \frac{1}{N} \sum_n \mathbf{x}_n, \qquad \Sigma = \frac{1}{N} \sum_n(\mathbf{x}_n - \boldsymbol{\mu}) (\mathbf{x}_n - \boldsymbol{\mu})^{T} $$

<br>

- 손글씨 숫자 학습 데이터에 세 가지 분포를 맞추고, 각 분포에서 표본을 뽑아 보았습니다.
    - **가우시안 1개, 화소끼리 독립 :** $$ \Sigma $$ 를 대각 행렬로 둡니다. 화소마다 따로 평균과 분산만 맞춥니다.
    - **가우시안 1개, 화소 간 상관 포함 :** $$ \Sigma $$ 를 전체 64 × 64 행렬로 둡니다.
    - **가우시안 10개의 혼합 :** 아래 식 (5.4)로 맞춥니다. 각 가우시안은 전체 공분산을 씁니다.
- 세 모델 모두 공분산이 특이 행렬이 되지 않도록 대각에 0.001을 더했고, 표본은 0 ~ 1 범위로 잘랐습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ae/vae_gauss_fit.png" alt="Drawing" style="width: 760px;"/></center>
<br>

| 분포 | 테스트 log-likelihood (화소 당, 높을수록 좋음) | 표본에서 가장 가까운 학습 영상까지 평균 거리 |
| --- | --- | --- |
| 가우시안 1개, 화소끼리 독립 | 0.42 | 1.99 |
| 가우시안 1개, 화소 간 상관 포함 | 0.73 | 1.63 |
| 가우시안 10개의 혼합 | **1.00** | **1.19** |
| (참고) 실제 테스트 영상 | – | 1.08 |

<br>

- **화소끼리 독립인 가우시안**은 화소마다 "평균적으로 이 정도 밝기" 만 알고 이웃 화소와 함께 획을 이룬다는 사실을 모릅니다. 그래서 숫자 근처에 점이 흩뿌려진 얼룩이 나옵니다. 3.5절에서 "화소마다 독립인 가우시안으로 샘플링하면 이미지가 되지 않는다" 고 했던 것이 이 결과입니다.
- **상관을 포함한 가우시안**은 이웃 화소가 함께 어두워지는 경향을 알아서 획 비슷한 덩어리가 생깁니다. 하지만 가우시안은 봉우리가 **하나뿐인** 분포입니다. 0과 1과 7처럼 서로 전혀 다른 모양들을 봉우리 하나로 덮으려니, 표본은 여러 숫자의 특징이 섞인 알아보기 힘든 모양이 됩니다.
- **가우시안 10개의 혼합**은 대부분 숫자로 읽히고, 실제 테스트 영상의 거리(1.08)에 가까운 1.19를 보입니다. 테스트 log-likelihood도 가장 높습니다.

<br>

- 이 혼합 모델이 왜 잘 되는 지 식으로 보면 VAE로 가는 길이 보입니다.

<br>

- $$ p(\mathbf{x}) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(\mathbf{x}; \, \boldsymbol{\mu}_k, \Sigma_k) \tag{5.4} $$

<br>

- 식 (5.4)에서 표본을 뽑는 방법은 두 단계입니다. 먼저 확률 $$ \pi_k $$ 로 봉우리 번호 $$ k $$ 를 고르고, 그 다음 $$ k $$ 번째 가우시안에서 $$ \mathbf{x} $$ 를 뽑습니다. 이 $$ k $$ 는 데이터에 적혀 있지 않은 **숨은 변수(latent variable)** 이고, "어떤 종류의 숫자를 쓸 것인가" 같은 역할을 합니다. 단순한 분포 여러 개를 숨은 변수로 엮었더니 복잡한 분포가 된 것입니다.
- 하지만 실제 영상에 이대로 쓰기는 어렵습니다.
    - 64 × 128 × 3 영상이라면 가우시안 하나의 공분산 행렬에만 약 3억 개($$ 24576 \times 24577/2 \approx 3.0 \times 10^{8} $$)의 값이 필요합니다.
    - 도로 영상의 다양성(장면, 날씨, 차량 배치의 조합)을 덮으려면 봉우리도 10개로는 턱없이 모자랍니다.

<br>

- VAE는 이 아이디어를 연속으로 바꾼 것입니다.
    - **숨은 변수 :** 봉우리 번호 $$ k $$ 대신 연속 벡터 $$ \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 를 씁니다.
    - **봉우리의 위치 :** 표로 저장하는 대신 decoder가 $$ \mathbf{z} $$ 로부터 계산합니다.
- 그러면 $$ \mathbf{z} $$ 가 조금씩 바뀔 때마다 봉우리도 조금씩 움직이므로, 사실상 **무한히 많은 가우시안의 혼합**이 됩니다. 다음 절의 식 (5.7)이 바로 식 (5.4)의 합을 적분으로 바꾼 모양입니다.

<br>

### **5.4. VAE의 목표 : $$ p_{\text{data}} $$ 에 가장 가까운 $$ p_\theta $$ 찾기**

<br>

- 5.3절에서 $$ p_{\text{data}} $$ 를 직접 구할 수는 없다는 것을 보았습니다. 그래서 방향을 바꿔, 신경망의 파라미터 $$ \theta $$ 로 정해지는 분포 $$ p_\theta(\mathbf{x}) $$ 를 만들고 이것이 $$ p_{\text{data}} $$ 를 닮도록 $$ \theta $$ 를 고릅니다. $$ p_\theta $$ 로 $$ p_{\text{data}} $$ 를 **추정**하는 것입니다.
- $$ p_\theta(\mathbf{x}) $$ 는 두 방향으로 읽을 수 있습니다. 3.1절의 표에서 같은 숫자를 행과 열로 다르게 읽었던 것과 같습니다.
    - **$$ \theta $$ 를 고정하고 $$ \mathbf{x} $$ 의 함수로 보면 :** 확률 분포입니다. 모든 $$ \mathbf{x} $$ 에 대해 적분하면 1입니다.
    - **$$ \mathbf{x} $$ 를 고정하고 $$ \theta $$ 의 함수로 보면 :** likelihood입니다. 3.1절의 표기로 쓰면 $$ p_\theta(\mathbf{x}):= p(\mathbf{x} \mid \theta) = \mathcal{L}(\theta; \mathbf{x}) $$ 입니다. 여기서 `:=` 는 "이렇게 정하자" 는 **정의** 기호입니다. 증명이나 계산으로 얻은 등식이 아니라 우리가 정한 약속이고, 정한 뒤로는 좌우를 같은 것으로 다룹니다. 이 글에서 앞으로 나오는 `:=` 는 모두 이 뜻입니다. 아래첨자 $$ \theta $$ 는 "$$ \theta $$ 로 정해진 분포" 라는 뜻이고, MLE의 조건부 표기와 같은 것입니다.

<br>

#### **두 분포가 얼마나 다른가 : KL divergence**

<br>

- "닮도록" 을 식으로 쓰려면 두 분포의 차이를 재는 잣대가 필요합니다. 생성 모델에서 기본으로 쓰는 잣대는 `KL divergence` 입니다.

<br>

- $$ D_{\mathrm{KL}} \left( p \, \| \, q \right) = \int p(\mathbf{x}) \log \frac{p(\mathbf{x})}{q(\mathbf{x})} \, d\mathbf{x} $$

<br>

- 여기서 쓰는 성질은 세 가지입니다. 정의와 증명은 [기초 정보 이론](https://gaussian37.io/ml-concept-basic_information_theory/) 글의 KL divergence 절에 정리해 두었습니다.
    - **항상 0 이상입니다.** $$ D_{\mathrm{KL}}(p \, \| \, q) \geq 0 $$ 이고, 0이 되는 것은 두 분포가 같을 때뿐입니다. 그래서 KL을 0으로 끌어내리는 것이 곧 두 분포를 같게 만드는 것입니다.
    - **엔트로피와 cross entropy의 차이입니다.** $$ D_{\mathrm{KL}}(p \, \| \, q) = H(p, q) - H(p) $$ 입니다. $$ p $$ 에서 나온 데이터를 $$ q $$ 기준으로 설명할 때 추가로 드는 비용이라고 볼 수 있습니다.
    - **순서를 바꾸면 값이 달라집니다.** $$ D_{\mathrm{KL}}(p \, \| \, q) \neq D_{\mathrm{KL}}(q \, \| \, p) $$ 입니다. 그래서 어느 쪽을 앞에 놓을 지가 의미를 가지며, 아래에서 따로 다룹니다.

<br>

#### **KL을 줄이는 것 = likelihood를 키우는 것**

<br>

- $$ p_{\text{data}} $$ 를 앞에, $$ p_\theta $$ 를 뒤에 놓고 KL을 두 항으로 나눕니다.

<br>

- $$ \begin{aligned} D_{\mathrm{KL}} \left( p_{\text{data}} \, \| \, p_\theta \right) & = \int p_{\text{data}}(\mathbf{x}) \log p_{\text{data}}(\mathbf{x}) \, d\mathbf{x} - \int p_{\text{data}}(\mathbf{x}) \log p_\theta(\mathbf{x}) \, d\mathbf{x} \\ & = \underbrace{-H(p_{\text{data}})}_{\theta \text{ 와 무관}} \; - \; \mathbb{E}_{\mathbf{x} \sim p_{\text{data}}} \left[ \log p_\theta(\mathbf{x}) \right] \end{aligned} \tag{5.5} $$

<br>

- 첫째 항은 데이터 분포 자신의 엔트로피입니다. 데이터가 정해지면 고정된 값이고, $$ \theta $$ 를 어떻게 바꿔도 변하지 않습니다. 그러므로 KL을 가장 작게 만드는 $$ \theta $$ 는 둘째 항을 가장 크게 만드는 $$ \theta $$ 와 같습니다.

<br>

- $$ \theta^{*} = \arg \min_{\theta} \; D_{\mathrm{KL}} \left( p_{\text{data}} \, \| \, p_\theta \right) = \arg \max_{\theta} \; \mathbb{E}_{\mathbf{x} \sim p_{\text{data}}} \left[ \log p_\theta(\mathbf{x}) \right] \tag{5.6} $$

<br>

- 우리는 $$ p_{\text{data}} $$ 를 모르지만 거기서 뽑힌 표본 $$ N $$ 개(데이터셋)는 가지고 있습니다. 그래서 기댓값을 표본 평균으로 바꾸면 됩니다.

<br>

- $$ \mathbb{E}_{\mathbf{x} \sim p_{\text{data}}} \left[ \log p_\theta(\mathbf{x}) \right] \approx \frac{1}{N} \sum_{n=1}^{N} \log p_\theta(\mathbf{x}_n) $$

<br>

- 이것은 3.6절 끝에서 "조건 없는 생성은 $$ -\frac{1}{N} \sum_n \log p_\theta(\mathbf{x}_n) $$ 을 줄인다" 고 했던 식에 부호만 반대인 것입니다. 정리하면 다음 세 문장이 모두 같은 말입니다.
    - $$ p_\theta $$ 를 $$ p_{\text{data}} $$ 에 KL로 가장 가깝게 만든다.
    - 데이터셋의 log-likelihood가 가장 큰 $$ \theta $$ 를 찾는다(MLE).
    - 데이터셋에 대한 NLL을 가장 작게 만든다.
- 이 유도는 기초 정보 이론 글의 6장 "KL divergence와 Log likelihood" 와 같은 내용을 생성 모델의 기호로 다시 쓴 것입니다.

<br>

- 하나 주의할 점이 있습니다. 식 (5.5)의 KL **값 자체**는 계산할 수 없습니다. 첫째 항에 $$ \log p_{\text{data}} $$ 가 들어 있기 때문입니다. 하지만 최적화에는 둘째 항만 필요하고, 둘째 항은 데이터셋만 있으면 계산됩니다. 그래서 "KL이 지금 정확히 얼마인 지는 모르지만, 줄이는 방향은 안다" 는 상태로 학습하게 됩니다.
- 이 글에서 다루는 VAE와 diffusion은 모두 식 (5.6)에서 출발합니다. 다만 둘 다 $$ \log p_\theta(\mathbf{x}) $$ 를 정확히 계산할 수 없어서, 그 하한(ELBO)을 대신 키웁니다(5.5절, 7장).

<br>

#### **왜 $$ p_{\text{data}} $$ 를 앞에 놓는가**

<br>

- KL은 순서를 바꾸면 값이 달라지므로 $$ D_{\mathrm{KL}}(p_\theta \, \| \, p_{\text{data}}) $$ 를 줄이는 선택지도 있습니다. 그런데 이쪽은 쓸 수가 없습니다.

<br>

- $$ D_{\mathrm{KL}} \left( p_\theta \, \| \, p_{\text{data}} \right) = \mathbb{E}_{\mathbf{x} \sim p_\theta} \left[ \log p_\theta(\mathbf{x}) - \log p_{\text{data}}(\mathbf{x}) \right] $$

<br>

- 모델이 만든 표본마다 $$ \log p_{\text{data}}(\mathbf{x}) $$ 를 계산해야 하는데, 그것이 바로 우리가 모르는 값입니다. 반면 $$ p_{\text{data}} $$ 를 앞에 놓으면 기댓값이 데이터에 대해 걸리고, 필요한 것은 데이터셋과 $$ \log p_\theta $$ 뿐입니다. **계산할 수 있는 방향이 이쪽뿐** 이라는 것이 첫째 이유입니다.

<br>

- 두 방향은 결과도 다릅니다. 봉우리가 두 개인 1차원 분포 $$ p_{\text{data}} = 0.5 \, \mathcal{N}(-2, 0.5^2) + 0.5 \, \mathcal{N}(2, 0.5^2) $$ 에 가우시안 하나를 맞춰 보았습니다. 1차원이라 $$ p_{\text{data}} $$ 를 알고 있으므로 두 방향 모두 수치 적분으로 계산하고 최소화할 수 있습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ae/vae_kl_direction.png" alt="Drawing" style="width: 760px;"/></center>
<br>

| 최소화한 것 | 맞춘 가우시안 | 가운데 빈 구간($$ \lvert x \rvert < 1 $$)에 둔 확률 | 놓친 데이터 |
| --- | --- | --- | --- |
| $$ D_{\mathrm{KL}}(p_{\text{data}} \, \| \, p_\theta) $$ (MLE) | 평균 0.00, 표준편차 2.06 | 37.2% | 없음 |
| $$ D_{\mathrm{KL}}(p_\theta \, \| \, p_{\text{data}}) $$ | 평균 2.00, 표준편차 0.50 | 2.3% | 왼쪽 봉우리 전체 (50%) |
| (참고) $$ p_{\text{data}} $$ |  | 2.3% |  |

<br>

- **$$ p_{\text{data}} $$ 를 앞에 놓으면 (MLE) :** 데이터가 있는 곳에서 $$ p_\theta $$ 가 0에 가까우면 $$ \log p_\theta \to - \infty $$ 가 되어 큰 벌을 받습니다. 그래서 두 봉우리를 **모두 덮도록** 넓게 퍼집니다. 결과는 데이터 전체의 평균과 분산을 그대로 맞춘 가우시안입니다. 그 대가로, 실제 데이터는 2.3%밖에 없는 가운데 빈 구간에 확률을 37.2%나 둡니다.
- **$$ p_\theta $$ 를 앞에 놓으면 :** $$ p_\theta $$ 가 확률을 둔 곳에 데이터가 없으면 벌을 받습니다. 그래서 봉우리 **하나에만** 딱 맞추고 다른 봉우리는 버립니다. 어느 봉우리를 고를 지는 시작점에 달려 있고, 이 실험은 0.5에서 시작해서 오른쪽을 골랐습니다.

<br>

- 첫째 결과는 5.3절에서 본 현상과 같습니다. 상관을 포함한 가우시안 하나를 MLE로 맞추면, 여러 숫자를 한꺼번에 덮으려다 그 사이의 "어느 숫자도 아닌" 영역에 확률이 실려 알아보기 힘든 표본이 나왔습니다.
- 생성 모델에게 "데이터의 일부를 아예 못 만드는 것" 은 받아들이기 어려운 실패입니다. 그래서 MLE 방향은 그대로 두고, 대신 **$$ p_\theta $$ 를 봉우리 여러 개를 표현할 수 있을 만큼 유연하게** 만드는 쪽을 택합니다. 그 방법이 아래의 latent variable입니다.

<br>

#### **latent variable로 $$ p_\theta $$ 를 유연하게**

<br>

- 5.3절과 위의 실험에서 본 것처럼 $$ p_\theta(\mathbf{x}) $$ 를 가우시안 하나로 두면 아무리 학습해도 복잡한 $$ p_{\text{data}} $$ 를 닮을 수 없습니다. 그래서 $$ p_\theta(\mathbf{x}) $$ 를 직접 정하지 않고, 다루기 쉬운 두 부품으로 **간접적으로** 만듭니다.
    - **prior $$ p(\mathbf{z}) $$ :** latent $$ \mathbf{z} $$ 의 분포입니다. 샘플링하기 쉬운 $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 로 정해 두고 학습하지 않습니다.
    - **decoder $$ p_\theta(\mathbf{x} \mid \mathbf{z}) $$ :** $$ \mathbf{z} $$ 가 주어졌을 때 $$ \mathbf{x} $$ 의 분포입니다. 신경망 $$ f_\theta $$ 가 $$ \mathbf{z} $$ 를 받아 분포의 파라미터를 냅니다.

<br>

- $$ p_\theta(\mathbf{x} \mid \mathbf{z}):= p \big(\mathbf{x} \mid f_\theta(\mathbf{z}) \big), \qquad \text{예 : } \; p \big(\mathbf{x} \mid f_\theta(\mathbf{z}) \big) = \mathcal{N} \big(\mathbf{x}; \, f_\theta(\mathbf{z}), \, \sigma^2 \mathbf{I} \big) $$

<br>

- 이 식은 **표기를 이렇게 정의한다**는 뜻입니다. $$ \mathbf{z} $$ 와 $$ f_\theta(\mathbf{z}) $$ 가 같다는 뜻이 아닙니다. $$ \mathbf{z} $$ 는 신경망의 입력이고, $$ f_\theta(\mathbf{z}) $$ 는 출력(예 : 가우시안의 평균)입니다.
    - **왼쪽 $$ p_\theta(\mathbf{x} \mid \mathbf{z}) $$ :** "θ에 따라 바뀌는, $$ \mathbf{z} $$ 가 주어졌을 때 $$ \mathbf{x} $$ 의 분포" 라는 이름만 붙인 것입니다. 아래첨자 θ는 θ가 어디에 쓰이는 지는 말하지 않고, 이 분포가 θ에 의존한다는 것만 표시합니다.
    - **오른쪽 $$ p(\mathbf{x} \mid f_\theta(\mathbf{z})) $$ :** 그 속을 연 것입니다. $$ p $$ 는 "파라미터를 받으면 가우시안을 돌려주는" 고정된 공식이라서 첨자가 없고, 학습으로 바뀌는 것은 신경망 $$ f_\theta $$ 뿐이라서 θ가 $$ f $$ 쪽으로 옮겨 갑니다.
    - "$$ \mid $$" 오른쪽에는 3.1절에서 본 대로 고정된 조건이 놓이는데, 오른쪽 식에서는 $$ \mathbf{z} $$ 자체가 아니라 **$$ \mathbf{z} $$ 로 계산한 분포의 파라미터**가 놓입니다. "$$ \mathbf{z} $$ 를 조건으로 준다" 를 "신경망으로 파라미터를 계산해 분포를 만든다" 로 구현한다는 뜻입니다.
- 논문마다 같은 것을 $$ p_\theta(\mathbf{x} \mid \mathbf{z}) = p(\mathbf{x} \mid \mathbf{z}; \, \theta) = p(\mathbf{x} \mid \mathbf{z}, \theta) $$ 처럼 다르게 쓰기도 합니다. 세미콜론 표기는 "$$ \mid $$" 뒤는 확률 변수, ";" 뒤는 파라미터라고 구분한 것입니다. 이 글에서는 **아래첨자는 "그 분포 안에 들어 있는 신경망의 파라미터"** 라고 정해 두고 읽습니다. 그래서 학습하지 않는 $$ p(\mathbf{z}) $$ 에는 첨자가 없고, 뒤에 나올 encoder $$ q_\phi(\mathbf{z} \mid \mathbf{x}) $$ 는 decoder와 다른 신경망이라 φ를 붙입니다.

<br>

- 이제 두 부품을 곱하면 $$ \mathbf{x} $$ 와 $$ \mathbf{z} $$ 의 joint 분포가 자연스럽게 **정의**됩니다. 모델을 우리가 설계하므로 곱의 법칙으로 정한 것입니다. 그리고 joint에서 $$ \mathbf{z} $$ 를 적분해 없애면(marginalization) 원하던 $$ p_\theta(\mathbf{x}) $$ 가 나옵니다.

<br>

- $$ p_\theta(\mathbf{x}, \mathbf{z}):= p_\theta(\mathbf{x} \mid \mathbf{z}) \, p(\mathbf{z}) $$

<br>

- 오른쪽의 $$ p(\mathbf{z}) $$ 에는 θ가 없는데 왼쪽의 joint에는 θ가 붙는 이유는 단순합니다. $$ p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 는 고정이라 θ를 바꿔도 그대로이고, decoder 쪽이 θ에 따라 바뀌므로 곱 전체가 θ에 따라 바뀝니다. 아래 1차원 예에서 같은 쌍 $$ (x, z) = (2.21, 0.8) $$ 에 서로 다른 decoder 두 개를 넣으면 다음과 같습니다.

<br>

| decoder | $$ p_\theta(x {=} 2.21 \mid z {=} 0.8) $$ | $$ p(z {=} 0.8) $$ | joint |
| --- | --- | --- | --- |
| $$ f_\theta(z) = 2 \tanh(3 z) $$ | 0.709 | 0.290 | 0.205 |
| $$ f_\theta(z) = z $$ | 0.015 | 0.290 | 0.004 |

<br>

- $$ p(z) $$ 칸은 그대로이고 decoder 칸과 joint 칸만 바뀝니다. 학습에서도 $$ \nabla_\theta \log p_\theta(\mathbf{x}, \mathbf{z}) = \nabla_\theta \log p_\theta(\mathbf{x} \mid \mathbf{z}) + \nabla_\theta \log p(\mathbf{z}) $$ 의 마지막 항은 0이라서, θ를 움직이는 것은 decoder 항뿐입니다.

<br>

- $$ p_\theta(\mathbf{x}) = \int p_\theta(\mathbf{x}, \mathbf{z}) \, d\mathbf{z} = \int p_\theta(\mathbf{x} \mid \mathbf{z}) \, p(\mathbf{z}) \, d\mathbf{z} \tag{5.7} $$

<br>

- 식 (5.7)은 5.3절의 가우시안 혼합 식 (5.4)에서 합을 적분으로 바꾼 것입니다. 봉우리 번호 $$ k $$ 대신 연속인 $$ \mathbf{z} $$ 를, 표에 저장된 봉우리 위치 대신 신경망이 계산한 $$ f_\theta(\mathbf{z}) $$ 를 쓴 것입니다.
- 하지만 식 (5.7)을 실제로 쓰려고 하면 두 가지가 막힙니다. 하나는 이 적분을 **계산**하는 것이고, 다른 하나는 이 분포에서 **뽑는** 것입니다. 둘은 이름이 비슷해 보이지만 서로 다른 능력이라서 나눠서 보겠습니다.

<br>

#### **밀도 계산과 샘플링 : 서로 다른 두 능력**

<br>

|  | 밀도 계산 (density evaluation) | 샘플링 (sampling) |
| --- | --- | --- |
| 입력 → 출력 | 이미지 $$ \mathbf{x} $$ 를 주면 → 숫자 $$ p_\theta(\mathbf{x}) $$ 를 돌려줌 | 아무것도 주지 않아도 → 새 이미지 $$ \mathbf{x} $$ 를 돌려줌 |
| 날씨 예 | "젖은 도로가 나올 확률은?" → 0.34 | 주사위를 굴리듯 하루치 도로 상태를 하나 만들어 냄 |
| 1차원 예 | $$ p_\theta(x {=} 2) \approx 0.30 $$ | 히스토그램의 점 하나하나 |
| 하는 질문 | "이 이미지는 얼마나 그럴듯한가?" | "그럴듯한 이미지를 하나 보여 줘" |

<br>

- **밀도 계산이 필요한 이유**
    - **학습 :** 식 (5.6)의 MLE는 데이터마다 $$ \log p_\theta(\mathbf{x}_n) $$ 의 **값**이 있어야 합니다. 값을 모르면 θ를 어느 쪽으로 움직여야 할 지 알 수 없습니다.
    - **평가 :** 5.3절에서 세 분포를 테스트 log-likelihood로 비교한 것처럼, 두 모델 중 어느 쪽이 데이터를 더 잘 설명하는 지 숫자로 비교할 수 있습니다.
    - **이상 탐지 :** 밀도가 아주 낮게 나오는 장면은 "학습 데이터에서 보지 못한 장면" 이라는 신호입니다. 자율주행에서는 처음 보는 도로 상황을 걸러 내는 데 쓸 수 있습니다.
- **샘플링이 필요한 이유**
    - **생성 그 자체 :** 이 글의 목표인 이미지 생성이 곧 샘플링입니다. 밀도가 아무리 정확해도 뽑을 수 없으면 이미지를 한 장도 만들 수 없습니다.
    - **데이터 만들기 :** 드문 상황의 학습 데이터나 시뮬레이션용 장면을 원하는 만큼 만들어 낼 수 있습니다.

<br>

- **밀도 계산이 어려운 이유 : 적분**
    - $$ p_\theta(\mathbf{x}) $$ 의 값 하나를 얻으려면 식 (5.7)대로 모든 $$ \mathbf{z} $$ 에 대해 적분해야 합니다. 이미지에서는 $$ \mathbf{z} $$ 가 수십 ~ 수백 차원이고 $$ f_\theta $$ 가 신경망이라 식으로 풀리지 않습니다.
    - 수치로 계산하려 해도 5.3절의 히스토그램처럼 축마다 10칸으로 나누면 $$ 10^{\dim \mathbf{z}} $$ 칸을 계산해야 합니다. 1차원 예에서 적분을 직접 할 수 있었던 것은 $$ z $$ 가 1차원이었기 때문입니다.
    - 비슷한 적분은 다른 모양으로도 나타납니다. 밀도를 $$ \tilde{p}(\mathbf{x}) / Z $$ 처럼 비례식으로만 알고 정규화 상수 $$ Z = \int \tilde{p}(\mathbf{x}) \, d\mathbf{x} $$ 를 모르는 경우가 많은데, $$ Z $$ 를 구하는 것도 같은 고차원 적분입니다.

<br>

- **샘플링이 어려운 이유 : 식이 있어도 뽑는 방법이 마땅치 않음**
    - 밀도 식이 주어졌다고 해서 거기서 뽑을 수 있는 것은 아닙니다. 대표적인 방법 네 가지와 고차원에서의 한계는 다음과 같습니다.

<br>

| 방법 | 어떻게 뽑나 | 필요한 것 | 고차원 이미지에서의 문제 |
| --- | --- | --- | --- |
| 역CDF (inverse transform) | 균등 난수 $$ u $$ 를 누적분포함수의 역함수 $$ F^{-1}(u) $$ 에 넣음 | $$ F $$ 와 그 역함수 | $$ F $$ 를 만드는 것 자체가 적분이고, 고차원에서는 격자로 계산할 수 없음 |
| 기각 샘플링 (rejection) | 쉬운 분포 $$ q $$ 에서 뽑고 $$ p / (M q) $$ 의 확률로 받아들임 | 모든 곳에서 $$ p \leq M q $$ 가 되는 $$ q $$ 와 $$ M $$ | 받아들일 확률 $$ 1/M $$ 이 차원에 대해 지수적으로 줄어듦 |
| 중요도 샘플링 (importance) | $$ q $$ 에서 뽑고 가중치 $$ p/q $$ 를 붙임 | $$ q $$ | 표본이 아니라 가중 평균만 얻음. 고차원에서는 가중치가 표본 몇 개에 몰림 |
| MCMC (Metropolis, Langevin 등) | 한 점에서 출발해 조금씩 움직이며 $$ p $$ 에 수렴시킴 | 비례식 $$ \tilde{p} $$ 나 $$ \nabla_\mathbf{x} \log p $$ | 수천 ~ 수만 step이 필요하고, 봉우리가 여러 개면 한 봉우리에 갇힘 |

<br>

- 기각 샘플링으로 차원의 영향을 숫자로 보면 분명합니다. 목표가 $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 이고 이것과 거의 같은 $$ q = \mathcal{N}(\mathbf{0}, 1.1^2 \mathbf{I}) $$ 를 쓴다고 해도, 필요한 $$ M $$ 이 $$ 1.1^{D} $$ 라서 받아들일 확률은 $$ 1.1^{-D} $$ 입니다.

<br>

| 차원 $$ D $$ | 받아들일 확률 $$ 1.1^{-D} $$ |
| --- | --- |
| 1 | 0.91 |
| 64 (8 × 8 손글씨) | 0.0022 |
| 24,576 (64 × 128 × 3 영상) | 약 $$ 10^{-1017} $$ |

<br>

- $$ q $$ 가 목표와 거의 같은데도 영상 크기에서는 사실상 한 장도 뽑을 수 없습니다. 실제 이미지 분포는 가우시안도 아니고 봉우리도 아주 많아서 사정은 이보다 훨씬 나쁩니다.
- 표의 방법들은 모두 "**주어진** $$ p $$ 에서 어떻게 뽑을까" 를 묻습니다. 그리고 그 $$ p $$ 가 고차원이고 복잡하면 모두 막힙니다. VAE는 질문을 뒤집습니다. **"처음부터 뽑기 쉬운 구조로 $$ p $$ 를 만들자."** 다음 내용이 그 방법입니다.
- 참고로 MCMC 중 Langevin dynamics는 score $$ \nabla_\mathbf{x} \log p(\mathbf{x}) $$ 를 따라 조금씩 움직이며 뽑는 방법이고, diffusion의 역방향 과정을 score로 해석하는 관점([2편 3.1절](https://gaussian37.io/dl-concept-diffusion2/))이 여기서 이어집니다.

<br>

#### **생성에는 식 (5.7)을 계산할 필요가 없다**

<br>

- 여기서 발상을 바꿉니다. 우리가 원하는 것은 $$ p_\theta(\mathbf{x}) $$ 의 식이 아니라 거기서 뽑은 **이미지**입니다. 그리고 식 (5.7)은 처음부터 "쉬운 분포 두 개의 연쇄" 로 만들어져 있으므로, 앞에서부터 차례로 뽑으면 됩니다. 이 방법을 `ancestral sampling` 이라고 부릅니다. 근사가 없고, 한 번에 끝나고, 적분이 필요 없습니다.
    - **1단계 :** $$ \mathbf{z} \sim p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 를 뽑습니다. 여기서 "~" 는 함수 $$ p $$ 에 값을 넣는 것이 아니라, $$ p $$ 가 정한 비율대로 **정의역에서 값 하나를 고른다**는 뜻입니다. 주사위를 던져 눈금 하나를 얻는 것과 같습니다.
    - **2단계 :** $$ \mathbf{x} \sim p_\theta(\mathbf{x} \mid \mathbf{z}) $$ 를 뽑습니다. 가우시안이라면 decoder가 낸 평균에 표준 가우시안 난수를 더하면 됩니다. $$ \mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \sigma^2 \mathbf{I}) $$ 와 $$ \mathbf{x} = \boldsymbol{\mu} + \sigma \boldsymbol{\varepsilon}, \; \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 는 같은 분포이기 때문입니다.
- 이렇게 얻은 쌍 $$ (\mathbf{x}, \mathbf{z}) $$ 는 joint $$ p_\theta(\mathbf{x}, \mathbf{z}) $$ 의 표본입니다. 여기서 $$ \mathbf{z} $$ 는 버리고 $$ \mathbf{x} $$ 만 남기는 것이 바로 식 (5.7)의 적분, 즉 "모든 $$ \mathbf{z} $$ 의 경우를 합치는 것" 과 같은 일을 합니다. 그래서 **남은 $$ \mathbf{x} $$ 는 정확히 $$ p_\theta(\mathbf{x}) $$ 를 따릅니다.** 적분을 한 번도 하지 않고도 $$ p_\theta(\mathbf{x}) $$ 에서 샘플링을 한 셈입니다.

<br>

- 셀 수 있는 예로 먼저 감을 잡아 보겠습니다. 3.1절의 "젖은 도로" 상황입니다. $$ z $$ 는 날씨, $$ x $$ 는 도로 상태입니다.

<br>

|  | $$ p(z) $$ | $$ p(x {=} \text{젖음} \mid z) $$ | $$ p(x {=} \text{마름} \mid z) $$ |
| --- | --- | --- | --- |
| 맑음 | 0.7 | 0.1 | 0.9 |
| 비 | 0.3 | 0.9 | 0.1 |

<br>

- **식으로 구하면 (marginalization) :** $$ p(\text{젖음}) = \sum_z p(\text{젖음} \mid z) \, p(z) = 0.1 \times 0.7 + 0.9 \times 0.3 = 0.34 $$ 입니다. 모든 날씨의 경우를 합친 것이고, 식 (5.7)의 적분이 하는 일과 같습니다.
- **두 단계로 뽑으면 :** 100일 동안 매일 날씨를 뽑고, 그 날씨에 맞는 확률로 도로 상태를 뽑아 (날씨, 도로) 일지를 씁니다. 평균적으로 맑은 날 70일 중 7일, 비 오는 날 30일 중 27일이 젖음이라서 젖은 날은 34일입니다.
- 이제 일지의 **날씨 칸을 가리고 도로 칸만 보면** 젖은 날의 비율이 34%로, 식으로 구한 0.34와 같습니다. 일지의 한 줄이 joint에서 뽑은 쌍 $$ (x, z) $$ 이고, 날씨 칸을 가리는 것이 "$$ x $$ 만 본다" 입니다. 두 단계로 뽑는 동안 0.34라는 숫자는 **한 번도 계산하지 않았는데도** 결과는 0.34를 따릅니다.
- 날씨처럼 경우가 두 개뿐이면 식으로 구하는 것도 쉽습니다. 하지만 이미지의 $$ \mathbf{z} $$ 는 연속인 고차원 벡터라서 "모든 경우를 합치는" 식은 계산할 수 없습니다. 반면 두 단계로 뽑는 것은 여전히 쉽습니다. 가우시안에서 하나 뽑고, decoder에 넣고, 노이즈를 더하면 됩니다. 우리가 원하는 것은 $$ p_\theta(\mathbf{x}) $$ 의 값이 아니라 거기서 나온 이미지이므로 이것으로 충분합니다.

<br>

- 1차원 예로 직접 확인했습니다. decoder가 학습 끝에 $$ f_\theta(z) = 2 \tanh(3 z) $$ 가 되었다고 **가정**하고, $$ p_\theta(x \mid z) = \mathcal{N}(x; \, f_\theta(z), \, 0.5^2) $$ 로 두었습니다.

<br>

| 회차 | 1단계 : $$ z \sim \mathcal{N}(0, 1) $$ | decoder 출력 $$ f_\theta(z) $$ | 2단계 : $$ x = f_\theta(z) + 0.5 \, \varepsilon $$ |
| --- | --- | --- | --- |
| 1 | 0.80 | 1.97 | 1.97 + 0.5 × 0.48 = 2.21 |
| 2 | −0.30 | −1.43 | −1.43 + 0.5 × 0.46 = −1.20 |
| 3 | 0.05 | 0.30 | 0.30 + 0.5 × 0.50 = 0.55 |

<br>
<center><img src="../assets/img/dl/concept/diffusion/ae/vae_ancestral.png" alt="Drawing" style="width: 900px;"/></center>
<br>

- 그림은 위 과정을 세 장면으로 나눈 것입니다.
    - **① 두 단계로 $$ (x, z) $$ 를 뽑는다 :** 회색 점 하나가 한 번 뽑은 쌍 $$ (x, z) $$ 입니다. 날씨 예의 일지 한 줄에 해당합니다. 점들은 파란 곡선(decoder 평균 $$ x = f_\theta(z) $$) 주변에 가로로 ±0.5 정도 흩어져 있습니다. 주황 점 세 개는 위 표의 세 회차입니다. 점들이 퍼진 모양이 joint $$ p_\theta(x, z) $$ 이고, 2차원 분포입니다.
    - **② $$ z $$ 는 버리고 $$ x $$ 만 남긴다 :** 각 점을 $$ x $$ 축으로 떨어뜨리는 것(투영)입니다. 날씨 칸을 가리고 도로 칸만 보는 것과 같습니다.
    - **③ 남은 $$ x $$ 들은 $$ p_\theta(x) $$ 를 따른다 :** 100만 번 뽑아 남은 $$ x $$ 의 히스토그램(회색)과 식 (5.7)을 수치 적분해서 구한 $$ p_\theta(x) $$ (파란 선)가 막대 하나 기준 최대 0.004 차이로 겹칩니다. $$ p_\theta(x {=} 2) \approx 0.30 $$, $$ p_\theta(x {=} 0) \approx 0.07 $$ 입니다.
- 정리하면 **marginal 분포는 joint 분포가 $$ x $$ 축에 드리운 그림자** 입니다. 식 (5.7)의 적분은 그 그림자의 높이를 계산하는 것이고, 두 단계 샘플링은 그림자를 이루는 점들을 직접 만드는 것입니다.
- 1단계의 $$ z $$ 도, 2단계의 노이즈도 봉우리가 하나인 가우시안인데 결과는 봉우리 두 개입니다. ①의 파란 곡선이 음수 $$ z $$ 를 −2 근처로, 양수 $$ z $$ 를 +2 근처로 보내서 분포를 둘로 갈랐습니다. 위의 실험에서 가우시안 하나로는 만들 수 없었던 모양입니다. **복잡함은 decoder의 비선형성이 만듭니다.**
- 그러면 생성 방법은 "가우시안에서 $$ \mathbf{z} $$ 를 뽑고 → decoder를 거쳐 → $$ \mathbf{x} $$ 를 뽑는다" 로 확정되고, 남은 일은 **decoder $$ p_\theta(\mathbf{x} \mid \mathbf{z}) $$ 를 잘 만드는 것** 하나뿐입니다. 날씨 예로 보면, 날씨 분포 $$ p(z) $$ 는 고정이니 생성 결과가 현실과 닮을 지는 날씨별 표 $$ p_\theta(x \mid z) $$ 가 얼마나 정확한가에 달려 있습니다. 위 1차원 예에서는 $$ 2 \tanh(3 z) $$ 를 가정했지만, 실제로는 데이터를 보고 θ를 조정해 이런 함수를 찾아내야 합니다. 5.1절에서 "VAE는 decoder가 주인공" 이라고 한 것이 이 뜻입니다.

<br>

#### **그러면 $$ \mathbf{z} $$ 는 왜 필요한가**

<br>

- 결국 우리가 하는 일이 "$$ p_\theta(\mathbf{x}) $$ 에서 뽑기" 라면 $$ \mathbf{z} $$ 를 거치지 않고 바로 뽑으면 되지 않을까요? 그럴 수 없습니다. $$ p_\theta(\mathbf{x}) $$ 를 정의한 식은 (5.7) 하나뿐이고, 그 식에서 $$ \mathbf{z} $$ 를 빼면 $$ p_\theta(\mathbf{x}) $$ 자체가 사라집니다. 날씨 예에서 "도로가 34% 확률로 젖는다" 는 분포가 날씨 70/30과 날씨별 표로 **만들어진** 것과 같습니다. "$$ p_\theta(\mathbf{x}) $$ 에서 뽑는다" 는 **목표**이고, $$ \mathbf{z} $$ 를 뽑고 decoder를 거치는 것이 그 목표를 이루는 **수단**입니다.
- 그렇다면 처음부터 $$ \mathbf{z} $$ 없이 $$ p_\theta(\mathbf{x}) $$ 를 정하면 어떨까요? 방법은 두 가지인데 둘 다 막힙니다.

<br>

| $$ p_\theta(\mathbf{x}) $$ 를 정하는 방법 | 복잡한 분포 표현 | 샘플링 | 결과 |
| --- | --- | --- | --- |
| (a) 단순한 식 (예 : 가우시안 하나) | ✘ | ✔ | 너무 단순함. 봉우리 두 개짜리 데이터에서 가운데 빈 구간에 37.2%를 둠 |
| (b) 복잡한 식을 직접 씀 | ✔ | ✘ | 뽑을 방법이 없음. 이미지라면 식을 쓰는 것조차 불가능 |
| $$ \mathbf{z} $$ + decoder | ✔ | ✔ | 같은 구간이 17.6%로 줄고 봉우리 두 개가 생김. 뽑는 것은 여전히 가우시안에서 하나 뽑기 |

<br>

- 즉 $$ \mathbf{z} $$ 는 **복잡한 분포를 쉽게 뽑을 수 있게 만드는 장치** 입니다. 무작위성은 뽑기 쉬운 가우시안 $$ \mathbf{z} $$ 가 맡고, 복잡함은 유연한 함수(decoder)가 맡습니다. decoder는 정해진 함수라서 같은 $$ \mathbf{z} $$ 를 넣으면 같은 평균 이미지가 나오므로, 생성할 때마다 다른 이미지가 나오는 이유는 거의 전부 $$ \mathbf{z} $$ 에 있습니다. 이미지의 무작위성을 $$ \mathbf{z} $$ 라는 적은 수의 숫자에 모아 둔 셈이고, 4장에서 본 "manifold 위의 좌표" 가 바로 이 $$ \mathbf{z} $$ 입니다.
- diffusion이 순수한 노이즈 $$ \mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 에서 생성을 시작하는 것도 같은 이유입니다. $$ \mathbf{x}_T $$ 가 $$ \mathbf{z} $$ 의 역할을 하고(7장), VAE는 decoder 한 번으로, diffusion은 작은 step 여러 번으로 그것을 이미지로 옮긴다는 차이만 있습니다.

<br>

#### **학습에는 식 (5.7)의 값이 필요하다**

<br>

- decoder를 "잘" 만든다는 기준은 식 (5.6)의 MLE, 즉 데이터 $$ \mathbf{x}_n $$ 의 $$ p_\theta(\mathbf{x}_n) $$ 을 키우는 것입니다. 이번에는 샘플이 아니라 **값**이 필요하므로 식 (5.7)의 적분을 피할 수 없습니다. 그래서 `Monte Carlo 근사` 를 씁니다.

<br>

- $$ p_\theta(\mathbf{x}) = \int p_\theta(\mathbf{x} \mid \mathbf{z}) \, p(\mathbf{z}) \, d\mathbf{z} \approx \frac{1}{L} \sum_{l=1}^{L} p_\theta(\mathbf{x} \mid \mathbf{z}^{(l)}), \qquad \mathbf{z}^{(l)} \sim p(\mathbf{z}) $$

<br>

- 식을 읽는 법부터 정리합니다.
    - **쉼표 뒤 $$ \mathbf{z}^{(l)} \sim p(\mathbf{z}) $$ :** 계산할 식의 일부가 아니라 "단, 여기서 쓰는 $$ \mathbf{z}^{(l)} $$ 은 $$ p(\mathbf{z}) $$ 에서 뽑은 것이다" 라는 조건입니다. 논문의 "where" 를 쉼표 하나로 줄여 쓴 것이고, 앞으로 $$ \mathbf{x}_t = \ldots, \; \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 처럼 자주 나옵니다.
    - **위첨자 $$ (l) $$ :** 거듭제곱이 아니라 "$$ l $$ 번째로 뽑은 표본" 이라는 번호입니다. 제곱과 구분하려고 괄호를 씌웁니다.
    - **$$ \mathbf{x} $$ 는 고정 :** 지금 확률을 계산하려는 데이터 한 장입니다. 그래서 $$ p_\theta(\mathbf{x} \mid \mathbf{z}) $$ 는 $$ \mathbf{z} $$ 만의 함수이고, 아래에서는 이것을 $$ g(\mathbf{z}):= p_\theta(\mathbf{x} \mid \mathbf{z}) $$ 라고 부르겠습니다.

<br>

- **Monte Carlo 근사는 적분(= 기댓값)을, 그 분포에서 무작위로 뽑은 표본들의 평균으로 대신 계산하는 방법** 입니다. 순서는 세 단계입니다.
    - **① 적분을 기댓값으로 읽습니다.** $$ \int g(\mathbf{z}) \, p(\mathbf{z}) \, d\mathbf{z} $$ 는 각 $$ \mathbf{z} $$ 의 값 $$ g(\mathbf{z}) $$ 를 "그 $$ \mathbf{z} $$ 가 나올 확률" 로 가중평균한 것이고, 이것이 기댓값 $$ \mathbb{E}_{\mathbf{z} \sim p(\mathbf{z})} [g(\mathbf{z})] $$ 의 정의입니다.
    - **② 그 분포에서 $$ \mathbf{z} $$ 를 $$ L $$ 개 뽑습니다.**
    - **③ 뽑은 것마다 $$ g $$ 를 계산해 단순 평균합니다.**
- 가장 쉬운 예는 주사위입니다. 눈의 기댓값은 $$ \sum_{k=1}^{6} k \cdot \frac{1}{6} = 3.5 $$ 이지만, 이 공식을 몰라도 주사위를 여러 번 던져 평균을 내면 3.5에 점점 가까워집니다. 4번 던져 2, 5, 6, 3이 나오면 4.0이고, 횟수를 늘릴수록 3.5로 다가갑니다(큰 수의 법칙). 이름은 카지노로 유명한 모나코의 몬테카를로에서 왔습니다.

<br>

- 그런데 ③에서 왜 $$ p(\mathbf{z}) $$ 를 곱하지 않고 **단순 평균** 을 낼까요? $$ \mathbf{z} $$ 가 이산이라고 하고, $$ L $$ 번 뽑는 동안 값 $$ z_k $$ 가 $$ n_k $$ 번 나왔다고 하면 단순 평균을 값별로 묶어 다시 쓸 수 있습니다.

<br>

- $$ \frac{1}{L} \sum_{l=1}^{L} g(z^{(l)}) = \sum_{k} g(z_k) \, \frac{n_k}{L} \; \longrightarrow \; \sum_{k} g(z_k) \, p(z_k) \qquad (L \to \infty) $$

<br>

- 많이 뽑으면 "뽑힌 비율" $$ n_k/L $$ 이 "나올 확률" $$ p(z_k) $$ 에 가까워지므로 단순 평균이 가중평균이 됩니다. **가중치 $$ p(\mathbf{z}) $$ 를 곱하는 대신, $$ p(\mathbf{z}) $$ 에서 뽑아서 자주 나오는 값이 자주 더해지게 한 것** 입니다. 가중치가 사라진 것이 아니라 "어디서 뽑는가" 로 옮겨 간 것이고, 그래서 쉼표 뒤의 조건 $$ \mathbf{z}^{(l)} \sim p(\mathbf{z}) $$ 가 꼭 필요합니다.
- 날씨 예로 확인하면, 100번 뽑아 맑음 70번, 비 30번이 나왔을 때 $$ \frac{1}{100}(0.1 \times 70 + 0.9 \times 30) = 0.1 \times 0.7 + 0.9 \times 0.3 = 0.34 $$ 로 식 (5.7)의 합과 같은 모양이 됩니다. 4번만 뽑아 맑음, 맑음, 비, 맑음이 나왔다면 $$ (0.1 + 0.1 + 0.9 + 0.1) / 4 = 0.30 $$ 입니다. 비율이 3/4, 1/4로 0.7, 0.3과 조금 달라서 참값 0.34와 차이가 납니다.
- 연속인 $$ \mathbf{z} $$ 도 같습니다. $$ \mathbf{z} $$ 축을 폭 $$ \Delta $$ 의 작은 칸으로 나누면 칸 $$ k $$ 에 들어갈 확률은 $$ p(z_k) \Delta $$ 이고 적분은 $$ \sum_k g(z_k) \, p(z_k) \, \Delta $$ 이므로, 뽑힌 비율이 $$ p(z_k) \Delta $$ 에 가까워진다는 같은 논리가 성립합니다.
- 등호가 아니라 ≈ 인 이유도 정리해 둡니다.
    - **평균적으로는 정확합니다 :** 뽑을 때마다 결과가 조금씩 다르지만 그 기댓값은 정확히 참값입니다. 이런 추정을 치우침이 없다(unbiased)고 합니다.
    - **한 번 계산한 값에는 오차가 있습니다 :** 크기는 대략 "값들이 퍼진 정도" 를 $$ \sqrt{L} $$ 로 나눈 만큼입니다. 오차를 10배 줄이려면 표본이 100배 필요합니다.
- 이 방법은 이미 여러 번 썼습니다. 식 (5.6)의 $$ \mathbb{E}_{p_{\text{data}}} $$ 를 데이터셋 평균으로 바꾼 것, loss를 mini-batch 평균으로 계산하는 것, 8.3절에서 time step $$ t $$ 를 하나씩 뽑아 학습하는 것이 모두 Monte Carlo 근사입니다.

<br>

- 이제 학습 상황을 날씨 예로 보겠습니다. 실제 데이터에는 **도로 칸만 있고 날씨 칸은 없습니다.** 이미지 데이터셋에 이미지만 있고 $$ \mathbf{z} $$ 는 적혀 있지 않은 것과 같고, latent(숨은) 변수라는 이름이 이 뜻입니다. 표의 $$ p(x \mid z) $$ 값들이 θ에 해당하고, 학습은 관측된 도로 상태들의 likelihood $$ p_\theta(x) = \sum_z p_\theta(x \mid z) \, p(z) $$ 가 커지도록 이 표를 고치는 일입니다. 이미지에서는 이 합(적분)을 위의 Monte Carlo 근사로 계산합니다.
- 말로 하면 "$$ \mathbf{z} $$ 를 $$ L $$ 개 뽑아서, 각 $$ \mathbf{z} $$ 가 이 $$ \mathbf{x} $$ 를 만들 가능성을 평균낸 것" 이고, 이 값을 키우는 θ를 찾으면 됩니다. 1차원 예에서 $$ x = 2 $$ 에 대해 계산하면 다음과 같습니다.

<br>

| $$ \mathbf{z}^{(l)} $$ | decoder 평균 | $$ p_\theta(x {=} 2 \mid z^{(l)}) $$ |
| --- | --- | --- |
| 0.80 | 1.97 | 0.796 |
| −0.30 | −1.43 | 0.00000000005 |
| 0.05 | 0.30 | 0.0024 |
| 세 개의 평균 |  | 0.266 |

<br>

- $$ z $$ 를 더 뽑으면 $$ L = 100 $$ 일 때 0.329, $$ L = 10{,}000 $$ 일 때 0.307, $$ L = 1{,}000{,}000 $$ 일 때 0.304로 참값 0.30에 가까워집니다.

#### **decoder를 가우시안으로 정하면 : 합과 곱**

<br>

- 지금까지 $$ p_\theta(\mathbf{x} \mid \mathbf{z}) $$ 를 "decoder가 파라미터를 내는 분포" 라고만 했습니다. 실제로 계산하려면 모양을 정해야 하는데, 가장 단순한 선택은 다음과 같습니다.
    - **정답 이미지 $$ \mathbf{x} $$ 는 가우시안을 따른다.**
    - **decoder는 평균만 낸다 :** $$ \boldsymbol{\mu}_\theta := f_\theta(\mathbf{z}^{(l)}) $$ 이고, 분산 $$ \sigma_x^2 $$ 는 신경망이 내지 않는 고정 상수입니다.
    - **픽셀끼리 독립이다 :** $$ \mathbf{z} $$ 가 주어졌을 때 픽셀 $$ D $$ 개가 서로 독립이라고 둡니다.

<br>

- $$ p \big(\mathbf{x} \mid f_\theta(\mathbf{z}^{(l)}) \big) = \prod_{i=1}^{D} \mathcal{N} \big(x_i \mid \mu_{\theta, i}, \, \sigma_x^2 \big), \qquad \boldsymbol{\mu}_\theta := f_\theta(\mathbf{z}^{(l)}) $$

<br>

- $$ x_i $$ 는 정답 이미지의 $$ i $$ 번째 픽셀, $$ \mu_{\theta, i} $$ 는 decoder 출력의 $$ i $$ 번째 값입니다. 대문자 파이 $$ \prod $$ 는 **곱**입니다(대문자 시그마 $$ \sum $$ 가 합). 서로 독립인 사건이 함께 일어날 확률은 각 확률의 곱이라서, "이미지 전체가 이렇게 나올 확률" 은 "픽셀 1이 이 값일 확률" × "픽셀 2가 이 값일 확률" × … 가 됩니다. log를 씌우면 곱이 합으로 바뀌고 상수를 빼면 3.3절의 MSE가 됩니다.

<br>

- $$ \log p \big(\mathbf{x} \mid f_\theta(\mathbf{z}) \big) = -\frac{1}{2 \sigma_x^2} \sum_{i=1}^{D}(x_i - \mu_{\theta, i})^2 + \text{const} $$

<br>

- 여기서 "가우시안으로 두면 안 된다고 하지 않았나?" 하는 의문이 들 수 있습니다. 안 된다고 한 것은 $$ p_\theta(\mathbf{x}) $$ **자체**를 가우시안 하나로 두는 것이었습니다. 지금 가우시안으로 둔 것은 $$ \mathbf{z} $$ 가 정해졌을 때의 $$ p_\theta(\mathbf{x} \mid \mathbf{z}) $$ 이고, 그 평균은 $$ \mathbf{z} $$ 에 따라 decoder가 옮깁니다. 위의 1차원 예에서 조건부는 가우시안이었지만 $$ p_\theta(x) $$ 는 봉우리가 두 개였던 것과 같습니다. **가우시안 하나는 단순해도, 평균이 다른 가우시안이 충분히 많이 모이면 복잡한 분포가 됩니다.**
- 픽셀 독립 가정도 같은 이유로 괜찮습니다. 5.3절에서 픽셀끼리 독립인 가우시안 하나로 뽑으면 얼룩만 나왔지만, 지금의 독립은 "$$ \mathbf{z} $$ 가 정해졌을 때" 만의 독립입니다. 1차원 예를 두 픽셀로 늘려 두 픽셀 모두 $$ x_i = 2 \tanh(3 z) + 0.5 \, \varepsilon_i $$ 로 만들면, $$ z \approx 0.8 $$ 로 고정했을 때 두 픽셀의 상관계수는 −0.01(사실상 독립)이지만 $$ z $$ 를 모르는 marginal에서는 0.92입니다. 같은 $$ \mathbf{z} $$ 를 공유하므로, 예를 들어 "굵은 4" 를 뜻하는 $$ \mathbf{z} $$ 라면 획에 해당하는 픽셀들이 **함께** 어두워집니다. 픽셀 사이의 관계는 $$ \mathbf{z} $$ 와 decoder가 만들고, 남는 노이즈만 픽셀마다 독립으로 둔 것입니다.

<br>

- 이 decoder를 Monte Carlo 식에 넣으면 합과 곱이 함께 나옵니다. 둘은 **서로 다른 것에 대해** 걸려 있습니다.

<br>

- $$ p_\theta(\mathbf{x}) \approx \frac{1}{L} \underbrace{\sum_{l=1}^{L}}_{\mathbf{z} \text{ 표본에 대해 : 평균}} \; \underbrace{\prod_{i=1}^{D}}_{\text{픽셀에 대해 : 곱}} \mathcal{N} \big(x_i \mid \mu_{\theta, i}(\mathbf{z}^{(l)}), \, \sigma_x^2 \big) $$

<br>

- **안쪽 곱 $$ \prod_i $$ 는 "그리고(and)" 입니다.** $$ \mathbf{z}^{(l)} $$ 하나를 고정하면 픽셀 1도, 픽셀 2도, …, 픽셀 $$ D $$ 도 맞아야 하므로 곱합니다. 이렇게 만든 것은 이미지 공간 위의 **가우시안 분포 하나**, 즉 중심이 $$ f_\theta(\mathbf{z}^{(l)}) $$ 인 $$ p_\theta(\mathbf{x} \mid \mathbf{z}^{(l)}) $$ 입니다.
- **바깥 평균 $$ \frac{1}{L} \sum_l $$ 은 "또는(or)" 의 평균입니다.** 이 이미지를 만든 원인이 $$ \mathbf{z}^{(1)} $$ 일 수도, $$ \mathbf{z}^{(2)} $$ 일 수도 있으니 원인 후보마다 구한 값을 평균냅니다. 날씨 예에서 맑은 날의 경우와 비 오는 날의 경우를 합친 것과 같습니다. 그냥 더하면 전체 면적이 $$ L $$ 이 되어 분포가 아니므로 $$ \frac{1}{L} $$ 을 곱해 평균을 냅니다. 결과는 각 가우시안에 같은 비중을 준 **가우시안 혼합**이고, 이것이 marginal $$ p_\theta(\mathbf{x}) $$ 의 **근사**입니다. 진짜 marginal은 모든 $$ \mathbf{z} $$ 의 가우시안을 $$ p(\mathbf{z}) $$ 의 비중대로 섞은 적분이고, $$ L $$ 이 커질수록 근사가 그것에 가까워집니다.
- 작은 예로 확인해 보겠습니다. 픽셀이 2개인 정답 이미지 $$ \mathbf{x} = (1.0, \, 0.0) $$, $$ \sigma_x = 0.5 $$ 이고, 뽑은 $$ \mathbf{z} $$ 두 개에 대해 decoder가 다음 평균을 냈다고 하겠습니다.

<br>

|  | decoder 평균 $$ \boldsymbol{\mu} $$ | 픽셀 1 : $$ \mathcal{N}(1.0 \mid \mu_1) $$ | 픽셀 2 : $$ \mathcal{N}(0.0 \mid \mu_2) $$ | 곱 $$ \prod_i $$ |
| --- | --- | --- | --- | --- |
| $$ \mathbf{z}^{(1)} $$ | (0.9, 0.1) | 0.782 | 0.782 | 0.612 |
| $$ \mathbf{z}^{(2)} $$ | (0.1, 0.9) | 0.158 | 0.158 | 0.025 |
| 평균 $$ \frac{1}{L} \sum_l $$ |  |  |  | 0.318 |

<br>

- 가로 방향이 곱입니다. $$ \mathbf{z}^{(1)} $$ 의 decoder 이미지는 정답과 닮아서 두 픽셀 모두 값이 크고, 곱도 큽니다. 세로 방향이 평균입니다. 두 원인 후보의 결과를 평균내면 $$ p_\theta(\mathbf{x}) \approx 0.318 $$ 입니다.
- 이 식이 하는 일은 **샘플링이 아니라 밀도 계산** 입니다. $$ \mathbf{z} $$ 를 뽑기는 하지만 그것은 계산을 위한 도구이고, 결과는 "주어진 이미지 $$ \mathbf{x} $$ 가 이 모델에서 얼마나 그럴듯한가" 라는 숫자입니다. 둘 다 $$ \mathbf{z} $$ 를 뽑는 ancestral sampling과 비교하면 차이가 분명합니다.

<br>

|  | 이 식 (Monte Carlo) | ancestral sampling |
| --- | --- | --- |
| 뽑는 것 | $$ \mathbf{z} $$ 여러 개 | $$ \mathbf{z} $$ 하나, 그 다음 $$ \mathbf{x} $$ 하나 |
| 얻는 것 | 주어진 $$ \mathbf{x} $$ 의 밀도 값 (숫자) | 새 이미지 $$ \mathbf{x} $$ (표본) |
| 쓰는 곳 | 학습 (MLE) | 생성 |

<br>

- 학습할 때는 데이터 $$ N $$ 장이 모두 함께 나올 확률을 키우므로 바깥에 곱이 하나 더 붙습니다. 정리하면 첨자가 세 개입니다.

<br>

| 첨자 | 무엇에 대해 | 기호 | 뜻 |
| --- | --- | --- | --- |
| $$ n $$ | 데이터 $$ N $$ 장 | $$ \prod_n $$ (log를 씌우면 $$ \sum_n $$) | 모든 데이터가 함께 나올 확률 (and) |
| $$ l $$ | 뽑은 $$ \mathbf{z} $$ $$ L $$ 개 | $$ \frac{1}{L} \sum_l $$ | 원인 후보들의 평균 (or) |
| $$ i $$ | 픽셀 $$ D $$ 개 | $$ \prod_i $$ | 모든 픽셀이 함께 맞을 확률 (and) |

<br>

- 그런데 여기에 log를 씌우면 문제가 생깁니다. 픽셀 곱 $$ \prod_i $$ 가 평균 $$ \sum_l $$ **안에** 들어 있고, $$ \log (a + b) \neq \log a + \log b $$ 이므로 log가 바깥 평균을 지나 안쪽 곱까지 들어가지 못합니다. 그래서 $$ \log p_\theta(\mathbf{x}) $$ 는 깔끔한 MSE 꼴이 되지 않습니다. 다음 절의 ELBO는 log를 평균 **안으로** 옮겨 $$ \mathbb{E}_{q} [\log p_\theta(\mathbf{x} \mid \mathbf{z})] $$ 꼴을 만들고, 그러면 안쪽이 바로 위의 MSE가 됩니다. VAE의 reconstruction loss가 MSE인 이유가 여기에 있습니다.

<br>

#### **직접 해 보기 : decoder만 학습하면 어떻게 되나**

<br>

- 지금까지의 식만으로도 학습은 할 수 있습니다. encoder 없이 decoder 하나를 두고, $$ \mathbf{z} $$ 를 $$ L $$ 개 뽑아 구한 $$ p_\theta(\mathbf{x}) $$ 의 근삿값을 키우면 됩니다. Monte Carlo(MC)로 근사한 likelihood를 최대화(MLE)한다는 뜻에서 MC-MLE라고 부를 수 있습니다. 4장에서 쓴 손글씨 숫자(8 × 8, 학습 1,347장)로 해 보겠습니다. $$ \mathbf{z} $$ 는 2차원, $$ L = 32 $$, $$ \sigma_x = 0.2 $$ 입니다.

<br>

```python
import math, torch, torch.nn as nn

decoder = nn.Sequential(nn.Linear(2, 128), nn.ReLU(),
                        nn.Linear(128, 256), nn.ReLU(),
                        nn.Linear(256, 64), nn.Sigmoid())   # z -> 평균 이미지 (픽셀 값이 0~1)

def log_px(x, L=32, sigma=0.2):  # x : (B, 64)
    z  = torch.randn(L, len(x), 2)   # (1) 이미지마다 z를 L개 (x와 상관없이 무작위)
    mu = decoder(z)   # (2) (L, B, 64)
    log_pixel = (-0.5 * math.log(2 * math.pi)   # (3) 픽셀별 log 밀도
                 - math.log(sigma)
                 - 0.5 * ((x - mu) / sigma) ** 2)

    # (4) 픽셀에 대한 곱
    # [수치 안정화 1] 밀도를 그대로 곱하면 너무 작아져 0이 된다 (0.5^784 = 약 1e-236)
    #                 log를 먼저 씌우면 곱이 합이 되어 평범한 크기의 숫자로 계산된다
    log_px_z = log_pixel.sum(dim=-1)   # (L, B)

    # (5) z에 대한 평균
    # [수치 안정화 2] 평균은 log가 아닌 원래 밀도로 내야 하지만, exp로 되돌리면 다시 0이 된다
    #                 logsumexp는 최댓값 m을 빼고 exp를 취한 뒤 m을 다시 더한다 (결과는 같은 값)
    #   예) log 밀도가 -800, -802, -810 일 때
    #       그대로    : log(0 + 0 + 0) = -inf
    #       logsumexp : -800 + log(1 + e^-2 + e^-10) = -799.87
    return torch.logsumexp(log_px_z, dim=0) - math.log(L)   # (B,)

loss = -log_px(x).mean()   # (6) 데이터 평균 (NLL)
```

<br>

- 위에서 정리한 첨자 세 개 $$ i, l, n $$ 이 코드의 (4), (5), (6)에 차례로 나옵니다.
- decoder의 마지막에 sigmoid를 둔 것은 픽셀 값이 0 ~ 1이므로 평균 $$ \mu $$ 도 그 범위 안에서만 나오게 하려는 것입니다.
- (1)의 $$ \mathbf{z} $$ 는 **정답 이미지 $$ \mathbf{x} $$ 를 보지 않고** 뽑습니다. 이것이 뒤에서 볼 비효율의 원인입니다.
- **(3)은 가우시안 밀도에 log를 씌운 것** 입니다. 분수 앞부분과 지수 부분이 세 항으로 나뉘어 코드의 세 줄이 됩니다.

<br>

- $$ \log \left[ \frac{1}{\sqrt{2 \pi} \, \sigma} \exp \left( -\frac{(x_i - \mu_i)^2}{2 \sigma^2} \right) \right] = -\frac{1}{2} \log 2 \pi \; - \; \log \sigma \; - \; \frac{1}{2} \left( \frac{x_i - \mu_i}{\sigma} \right)^2 $$

<br>

- 앞의 두 항은 $$ \sigma $$ 를 고정했으므로 상수이고, 학습에 영향을 주는 것은 마지막 항(제곱 오차)뿐입니다. 그래도 상수를 남겨 두면 log-likelihood의 실제 값을 구할 수 있어서 모델끼리 비교할 수 있습니다.
- **(4)에서 곱하지 않고 log의 합을 쓰는 이유는 숫자가 너무 작아지기 때문** 입니다. 3.6절에서 본 것과 같은 문제입니다. 28 × 28 이미지에서 픽셀마다 밀도가 0.5라고만 해도 $$ 0.5^{784} \approx 10^{-236} $$ 이고, float32가 표현하는 가장 작은 수(약 $$ 10^{-45} $$)보다 훨씬 작아 그냥 0이 됩니다. 픽셀이 64개뿐인 이 실험에서도 (이미지, $$ \mathbf{z} $$) 쌍의 약 6%는 밀도로 바꾸는 순간 0이 됩니다.
- **(5)의 `logsumexp` 는 log 값에서 바로 평균을 구하는 방법** 입니다. 평균은 log가 아니라 원래 밀도로 내야 하므로 exp로 되돌려야 하는데, 그대로 되돌리면 방금 본 대로 0이 됩니다. 그래서 가장 큰 값 $$ m $$ 을 먼저 빼고 계산한 뒤 다시 더합니다.

<br>

- $$ \log \frac{1}{L} \sum_{l} e^{a_l} = m + \log \sum_{l} e^{a_l-m} - \log L, \qquad a_l = \log p_\theta(\mathbf{x} \mid \mathbf{z}^{(l)}), \; \; m = \max_l a_l $$

<br>

- 가장 큰 항이 $$ e^0 = 1 $$ 이 되므로 합이 0이 되는 일이 없습니다. 수식으로는 같은 값이고, 계산만 안전하게 바꾼 것입니다.

<br>

- Adam으로 10,000 step 학습한 결과입니다. 숫자의 정답도, encoder도 쓰지 않았습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ae/vae_decoder_only.png" alt="Drawing" style="width: 900px;"/></center>
<br>

- **decoder만으로도 생성이 됩니다.** 가운데 그림은 $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 에서 뽑은 $$ \mathbf{z} $$ 100개를 decoder에 넣은 것입니다. 실제 영상보다 흐리고 가끔 두 숫자가 섞인 모양도 있지만, 대부분 숫자로 읽힙니다. 오른쪽처럼 $$ \mathbf{z} $$ 를 조금씩 옮기면 모양도 이어서 바뀝니다.
- 정답 $$ \mathbf{z} $$ 를 알려 준 적이 없는데 어떻게 배웠을까요? loss를 미분해 보면 답이 나옵니다.

<br>

- $$ \nabla_\theta \log \frac{1}{L} \sum_{l} p_\theta(\mathbf{x} \mid \mathbf{z}^{(l)}) = \sum_{l} w_l \, \nabla_\theta \log p_\theta(\mathbf{x} \mid \mathbf{z}^{(l)}), \qquad w_l = \frac{p_\theta(\mathbf{x} \mid \mathbf{z}^{(l)})}{\sum_{k} p_\theta(\mathbf{x} \mid \mathbf{z}^{(k)})} $$

<br>

- 뽑은 $$ \mathbf{z} $$ 마다 비중 $$ w_l $$ 이 붙고, 정답 이미지를 잘 그린 $$ \mathbf{z} $$ 일수록 비중이 큽니다. 즉 32개 중 **우연히 가장 비슷하게 그린 $$ \mathbf{z} $$ 가 그 이미지를 맡아** 더 비슷하게 그리도록 학습됩니다. 이것이 반복되면서 $$ \mathbf{z} $$ 공간이 숫자들에게 나뉩니다.
- 학습이 끝난 모델에서 테스트 데이터의 첫 번째 영상으로 이 비중을 그려 보았습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ae/vae_mc_weights.png" alt="Drawing" style="width: 860px;"/></center>
<br>

- 32개를 평균낸다고 했지만 **하나가 99.7%를 차지합니다.** 테스트 450장 전체에서도 가장 큰 하나의 비중이 평균 90%를 넘습니다. 나머지 $$ \mathbf{z} $$ 는 decoder를 통과시키는 계산만 하고 학습에는 거의 기여하지 않습니다.
- 게다가 맡은 $$ \mathbf{z} $$ 가 꼭 알맞은 것도 아닙니다. 정답은 숫자 2인데 뽑힌 것은 3에 가까운 모양입니다. 32개 중 2처럼 생긴 것도 있었지만 획의 위치가 달라 픽셀 거리로는 더 멀었습니다. 이번에 더 좋은 $$ \mathbf{z} $$ 가 뽑히지 않았기 때문이고, 다음에 다시 뽑으면 또 다른 $$ \mathbf{z} $$ 가 이 영상을 맡습니다.

<br>

- 이 방식으로 log-likelihood를 비교할 때 주의할 점이 하나 있습니다. **같은 모델이라도 $$ L $$ 에 따라 값이 달라집니다.** 위에서 학습한 decoder를 그대로 두고, 평가할 때 뽑는 개수만 바꿔 보았습니다(세 번 학습한 평균).

<br>

| 평가에 쓴 $$ L $$ | 32 | 1,000 | 10,000 | 200,000 |
| --- | --- | --- | --- | --- |
| 테스트 log-likelihood | 10.9 | 16.3 | 16.5 | 16.5 |

<br>

- 많이 뽑을수록 정답과 닮은 $$ \mathbf{z} $$ 가 걸릴 가능성이 커지기 때문입니다. $$ p_\theta(\mathbf{x}) $$ 의 추정은 치우침이 없지만, 거기에 log를 씌운 값은 평균적으로 실제보다 **낮게** 나오고 $$ L $$ 이 커질수록 실제 값에 가까워집니다. 그래서 학습은 $$ L = 32 $$, 평가는 더 큰 $$ L $$ 로 했다면 평가 쪽 NLL이 더 낮게 나올 수 있고, 이것을 "처음 보는 데이터를 더 잘 맞혔다" 로 읽으면 안 됩니다. 비교하려면 $$ L $$ 을 같게 맞춰야 합니다.

<br>

#### **되지만 비효율적이다 : encoder가 필요한 이유**

<br>

- 얼마나 비효율적인지 재 보았습니다. 같은 decoder를 **(가) 위처럼 혼자 학습한 것**과 **(나) 다음 절부터 설명할 encoder와 함께 학습한 것(VAE)** 으로 나누고, $$ \mathbf{z} $$ 의 차원을 2, 8, 32로 바꿨습니다. 표의 값은 seed를 바꿔 세 번 학습한 평균이고, log-likelihood는 두 경우 모두 prior에서 $$ \mathbf{z} $$ 20만 개를 뽑아 위의 Monte Carlo 식으로 계산했습니다. (나)의 8차원과 32차원은 20만 개로도 값이 아직 조금씩 오르는 중이라 실제 값은 표보다 약간 더 클 수 있습니다.

<br>

| 테스트 log-likelihood (이미지 한 장당, 높을수록 좋음) | (가) decoder만 학습 | (나) encoder와 함께 학습 |
| --- | --- | --- |
| $$ \mathbf{z} $$ 2차원 | 16.5 | 20.3 |
| $$ \mathbf{z} $$ 8차원 | 17.6 | 24.3 |
| $$ \mathbf{z} $$ 32차원 | 17.6 | 24.4 |

<br>

- **decoder만 학습하면 $$ \mathbf{z} $$ 를 늘려도 거의 좋아지지 않습니다.** 2차원에서 8차원으로 늘렸을 때 (가)는 1.1, (나)는 4.0 올랐습니다. 세 번의 학습에서 값의 차이는 0.7 이내였으므로 우연으로 볼 크기는 아닙니다. 32개를 무작위로 뽑아서는 여러 차원을 세밀하게 나눠 쓰는 법을 배우지 못하는 것입니다.
- **좋은 decoder일수록 알맞은 $$ \mathbf{z} $$ 를 우연히 뽑기 어렵습니다.** prior에서 뽑은 20만 개 가운데 한 영상의 밀도 계산에 실제로 기여하는 개수를 비중 $$ w_l $$ 로 세어 보면($$ 1 / \sum_l w_l^2 $$, 테스트 영상의 중앙값) 다음과 같습니다.

<br>

| decoder | 20만 개 중 기여하는 $$ \mathbf{z} $$ | 비율 |
| --- | --- | --- |
| (가) 2차원 | 약 1,580개 | 0.8% |
| (나) 2차원 | 약 520개 | 0.3% |
| (나) 8차원 | 약 14개 | 0.007% |
| (나) 32차원 | 약 10개 | 0.005% |

<br>

- (나) 8차원 decoder라면 평균 1만 4천 개를 뽑아야 쓸모 있는 $$ \mathbf{z} $$ 가 하나 나옵니다. $$ L = 32 $$ 로 학습해서는 이런 decoder에 도달하기 어렵습니다. 8 × 8 숫자에서도 이 정도이므로, 더 크고 다양한 이미지라면 비율은 더 낮을 것으로 예상할 수 있습니다.
- 대부분은 0에 가깝고 아주 드물게 큰 값이 나오므로, 앞에서 본 Monte Carlo 오차의 분자 "값들이 퍼진 정도" 가 매우 큰 경우입니다. 당첨 확률이 낮은 복권을 무작위로 사는 것과 같습니다. 여러 장을 사는 것($$ L $$ 을 키우기)보다 **당첨될 법한 것을 골라 사는 편**이 낫습니다.

<br>

#### **$$ \mathbf{z} $$ 를 어디서 뽑을 것인가**

<br>

- 그러면 prior $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 보다 나은 분포는 무엇일까요? 이미지 $$ \mathbf{x} $$ 를 이미 보았으므로, **그 $$ \mathbf{x} $$ 를 만들었을 법한 $$ \mathbf{z} $$ 의 분포**, 즉 posterior $$ p_\theta(\mathbf{z} \mid \mathbf{x}) $$ 에서 뽑으면 됩니다. 앞에서 2차원으로 학습한 decoder는 latent 공간이 평면이라 posterior를 격자로 직접 계산할 수 있습니다. 테스트 데이터의 첫 번째 영상으로 그려 보았습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ae/vae_posterior_z.png" alt="Drawing" style="width: 900px;"/></center>
<br>

- 파란 점은 prior에서 뽑은 $$ \mathbf{z} $$ 8개, 주황 영역은 이 영상의 posterior입니다. prior에서 뽑은 $$ \mathbf{z} $$ 는 7, 5, 6, 4처럼 정답과 상관없는 숫자를 그리고, 주황 영역에서 뽑은 $$ \mathbf{z} $$ 는 여덟 번 모두 정답과 비슷한 모양을 그립니다. posterior의 95%가 들어 있는 영역에 prior에서 뽑은 $$ \mathbf{z} $$ 가 떨어질 확률은 약 0.35%, 즉 300개에 하나 정도입니다.
- 헷갈리기 쉬운 점을 정리해 둡니다. **바꾸는 것은 학습할 때 $$ \mathbf{z} $$ 를 뽑는 곳이지, 생성의 시작점이 아닙니다.** 새 이미지를 생성할 때는 참고할 $$ \mathbf{x} $$ 가 없으므로 여전히 prior에서 뽑습니다.

<br>

|  | $$ \mathbf{z} $$ 를 뽑는 곳 | 이유 |
| --- | --- | --- |
| 학습 | $$ \mathbf{x} $$ 를 보고 정한 분포 $$ q(\mathbf{z} \mid \mathbf{x}) $$ | 정답 이미지에 맞는 $$ \mathbf{z} $$ 로 decoder를 가르치기 위해 |
| 생성 | prior $$ p(\mathbf{z}) $$ | 볼 수 있는 $$ \mathbf{x} $$ 가 없음 |

<br>

- 그런데 뽑는 곳을 마음대로 바꾸면 단순 평균을 쓸 수 없습니다. 가중치 $$ p(\mathbf{z}) $$ 가 "어디서 뽑는가" 에 들어 있었기 때문입니다. 대신 $$ q $$ 를 곱하고 나누면 **근사 없이 정확한 등식**이 됩니다.

<br>

- $$ p_\theta(\mathbf{x}) = \int p_\theta(\mathbf{x} \mid \mathbf{z}) \, p(\mathbf{z}) \, d\mathbf{z} = \int q(\mathbf{z} \mid \mathbf{x}) \, \frac{p_\theta(\mathbf{x} \mid \mathbf{z}) \, p(\mathbf{z})}{q(\mathbf{z} \mid \mathbf{x})} \, d\mathbf{z} = \mathbb{E}_{q(\mathbf{z} \mid \mathbf{x})} \left[ \frac{p_\theta(\mathbf{x} \mid \mathbf{z}) \, p(\mathbf{z})}{q(\mathbf{z} \mid \mathbf{x})} \right] $$

<br>

- 즉 $$ q $$ 에서 뽑고, 뽑는 비율이 달라진 만큼 $$ p(\mathbf{z}) / q(\mathbf{z} \mid \mathbf{x}) $$ 로 보정합니다. 위의 방법 비교 표에서 본 중요도 샘플링입니다. 날씨 예로 $$ p(\text{젖음}) = 0.34 $$ 를 세 가지 $$ q $$ 로 구해 보겠습니다. 날씨 하나를 뽑았을 때 얻는 값은 비일 때 $$ 0.9 \times 0.3/q(\text{비}) $$, 맑을 때 $$ 0.1 \times 0.7/q(\text{맑음}) $$ 입니다.

<br>

| 날씨를 뽑는 분포 $$ q $$ | 비가 뽑히면 | 맑음이 뽑히면 | 평균 | 값의 표준편차 |
| --- | --- | --- | --- | --- |
| prior (비 30%) | 0.90 | 0.10 | 0.34 | 0.37 |
| 중간 (비 60%) | 0.45 | 0.175 | 0.34 | 0.13 |
| posterior (비 79%) | 0.34 | 0.34 | 0.34 | **0** |

<br>

- **어떤 $$ q $$ 를 써도 평균은 정확히 0.34입니다.** 달라지는 것은 한 번 뽑았을 때 값이 얼마나 들쭉날쭉한가입니다. $$ q $$ 가 posterior에 가까울수록 줄어들고, posterior와 같으면 한 번만 뽑아도 정확한 값이 나옵니다. 여기서 posterior는 베이즈 정리로 $$ p(\text{비} \mid \text{젖음}) = 0.27/0.34 = 0.79 $$ 입니다.
- 문제는 이 posterior를 구하려면 분모에 $$ p_\theta(\mathbf{x}) $$ 가 필요하다는 것입니다. 바로 우리가 구하려던 값입니다. 날씨나 2차원 평면에서는 직접 계산할 수 있었지만, 일반적인 이미지 모델에서는 그럴 수 없습니다.
- 그래서 posterior를 흉내 내는 신경망 $$ q_\phi(\mathbf{z} \mid \mathbf{x}) $$ 를 따로 두고 함께 학습합니다. 이것이 `encoder` 입니다. 그리고 $$ \log p_\theta(\mathbf{x}) $$ 를 근사 없이 $$ q_\phi $$ 로 다시 전개한 결과가 다음 절의 식 (5.8)입니다.

<br>

### **5.5. ELBO 항등식**

<br>

- 이제 $$ \log p_\theta(\mathbf{x}) $$ 를 근사 없이 다른 모양으로 바꿔 보겠습니다. 도구는 $$ \mathbf{z} $$ 의 분포 $$ q(\mathbf{z} \mid \mathbf{x}) $$ 하나입니다. $$ q \geq 0 $$ 이고 적분하면 1인 분포라면 **무엇이든 괜찮습니다.** 어떤 $$ q $$ 를 고를지는 식을 다 만든 뒤에 정하겠습니다.

<br>

- $$ \begin{aligned} \log p_\theta(\mathbf{x}) & = \int q(\mathbf{z} \mid \mathbf{x}) \, \log p_\theta(\mathbf{x}) \, d\mathbf{z} \\ & = \int q(\mathbf{z} \mid \mathbf{x}) \, \log \frac{p_\theta(\mathbf{x}, \mathbf{z})}{p_\theta(\mathbf{z} \mid \mathbf{x})} \, d\mathbf{z} \\ & = \int q(\mathbf{z} \mid \mathbf{x}) \, \log \left( \frac{p_\theta(\mathbf{x}, \mathbf{z})}{q(\mathbf{z} \mid \mathbf{x})} \cdot \frac{q(\mathbf{z} \mid \mathbf{x})}{p_\theta(\mathbf{z} \mid \mathbf{x})} \right) d\mathbf{z} \\ & = \int q(\mathbf{z} \mid \mathbf{x}) \, \log \frac{p_\theta(\mathbf{x}, \mathbf{z})}{q(\mathbf{z} \mid \mathbf{x})} \, d\mathbf{z} + \int q(\mathbf{z} \mid \mathbf{x}) \, \log \frac{q(\mathbf{z} \mid \mathbf{x})}{p_\theta(\mathbf{z} \mid \mathbf{x})} \, d\mathbf{z} \end{aligned} $$

<br>

- 한 줄씩 보면 다음과 같습니다.
    - **첫째 줄** : $$ \log p_\theta(\mathbf{x}) $$ 에는 $$ \mathbf{z} $$ 가 없으므로 적분 안에서 상수입니다. $$ \int q \, d\mathbf{z} = 1 $$ 을 곱한 것뿐이라 값이 그대로입니다.
    - **둘째 줄** : 조건부 확률의 정의 $$ p_\theta(\mathbf{z} \mid \mathbf{x}) = p_\theta(\mathbf{x}, \mathbf{z}) / p_\theta(\mathbf{x}) $$ 를 $$ p_\theta(\mathbf{x}) $$ 에 대해 풀어 넣었습니다. 이렇게 해야 식 안에 $$ \mathbf{z} $$ 가 나타납니다.
    - **셋째 줄** : 분자와 분모에 같은 $$ q $$ 를 곱했습니다.
    - **넷째 줄** : 곱의 log를 합으로 나눴습니다. 뒤의 적분은 5.4절에서 본 KL divergence의 정의와 똑같은 모양입니다.
- 기댓값과 KL 기호로 줄여 쓰면 이 글 전체에서 가장 중요한 식이 됩니다.

<br>

- $$ \log p_\theta(\mathbf{x}) = \underbrace{\mathbb{E}_{q(\mathbf{z} \mid \mathbf{x})} \left[ \log \frac{p_\theta(\mathbf{x}, \mathbf{z})}{q(\mathbf{z} \mid \mathbf{x})} \right]}_{\text{ELBO}} + \underbrace{D_{\mathrm{KL}} \left( q(\mathbf{z} \mid \mathbf{x}) \parallel p_\theta(\mathbf{z} \mid \mathbf{x}) \right)}_{\geq 0} \tag{5.8} $$

<br>

- 좌변 $$ \log p_\theta(\mathbf{x}) $$ 를 `evidence` 라고 부릅니다. 지금의 모델이 이 이미지를 얼마나 그럴듯하게 보는지, 즉 관측된 데이터가 모델을 얼마나 뒷받침하는지를 나타내는 값이기 때문입니다. KL은 항상 0 이상이므로 $$ \log p_\theta(\mathbf{x}) \geq \text{ELBO} $$ 이고, 그래서 이름이 `ELBO(Evidence Lower BOund)` 입니다.
- 다른 자료에서는 Jensen 부등식 $$ \log \mathbb{E}[\cdot] \geq \mathbb{E}[\log(\cdot)] $$ 으로 ELBO를 유도하기도 합니다. 5.4절 끝의 중요도 샘플링 식에 log를 씌우고 log를 기댓값 안으로 넣으면 같은 ELBO가 나옵니다. 다만 그 방법은 "작거나 같다" 까지만 알려 줍니다. 식 (5.8)은 **얼마나 작은지가 정확히 KL만큼**이라는 것까지 알려 주므로, 이 글에서는 이쪽을 씁니다.

<br>

#### **숫자로 확인하기**

<br>

- 5.4절의 날씨 예로 식 (5.8)을 확인해 보겠습니다. 관측은 "땅이 젖음", latent는 날씨이고, $$ p(\text{젖음}) = 0.34 $$ 이므로 좌변은 $$ \log 0.34 = -1.079 $$ 입니다. $$ q $$ 를 세 가지로 바꿔 봅니다.

<br>

| $$ q(\text{비}) $$ | ELBO | KL | 합 |
| --- | --- | --- | --- |
| 0.30 (prior와 같게) | -1.643 | 0.565 | **-1.079** |
| 0.60 | -1.176 | 0.098 | **-1.079** |
| 0.794 (posterior와 같게) | -1.079 | 0 | **-1.079** |

<br>

- $$ q $$ 를 어떻게 골라도 합은 같습니다. $$ q $$ 는 좌변을 **ELBO와 KL로 나누는 비율만** 바꿉니다. 그리고 $$ q $$ 가 posterior와 같아지면 KL이 0이 되어 ELBO가 좌변과 정확히 같아집니다.

<br>

#### **ELBO만 키우면 정말 log p(x)도 커지는가**

<br>

- 우리가 키우고 싶은 것은 좌변입니다. 그런데 KL 항에 들어 있는 $$ p_\theta(\mathbf{z} \mid \mathbf{x}) = p_\theta(\mathbf{x} \mid \mathbf{z}) \, p(\mathbf{z}) / p_\theta(\mathbf{x}) $$ 의 분모가 바로 우리가 구하지 못하는 $$ p_\theta(\mathbf{x}) $$ 입니다. 그래서 KL은 계산할 수 없고, 계산할 수 있는 것은 ELBO뿐입니다. ELBO에는 $$ p_\theta(\mathbf{x} \mid \mathbf{z}) $$, $$ p(\mathbf{z}) $$, $$ q $$ 만 있어서 샘플링으로 추정할 수 있습니다.
- 여기에 함정이 있습니다. **$$ q $$ 를 아무렇게나 정해 놓고 $$ \theta $$ 로 ELBO만 키우면, 좌변은 오히려 작아질 수 있습니다.** ELBO가 커진 것보다 KL이 더 많이 줄어드는 경우입니다. 날씨 예에서 $$ q(\text{비}) = 0.1 $$ 로 잘못 고정하고, 날씨별로 땅이 젖을 확률(이것이 모델의 $$ \theta $$ 에 해당합니다)만 바꿔 보겠습니다.

<br>

| $$ p(\text{젖음} \mid \text{비}) $$, $$ p(\text{젖음} \mid \text{맑음}) $$ | ELBO | KL | $$ \log p(\text{젖음}) $$ |
| --- | --- | --- | --- |
| 0.9, 0.1 (바꾸기 전) | -2.199 | 1.120 | -1.079 |
| 0.2, 0.35 (바꾼 후) | **-1.222** | 0.035 | **-1.187** |

<br>

- ELBO는 0.98이나 커졌는데 정작 좌변은 0.11 작아졌습니다. 모델이 데이터를 더 잘 설명하게 된 것이 아니라, 자기 posterior를 잘못된 $$ q $$ 쪽으로 끌고 간 것입니다. 게다가 실제 문제에서는 KL을 계산할 수 없으므로 이런 일이 일어나도 알 수 없습니다.
- 그래서 **$$ q $$ 의 역할이 정해집니다. KL을 최대한 없애서 ELBO를 좌변에 바짝 붙여 두는 것**입니다. 지금의 $$ \theta $$ 에서 KL이 0이라고 하고, $$ \theta $$ 를 $$ \theta' $$ 로 바꿔 ELBO를 키웠다고 하겠습니다. 그러면 좌변이 반드시 커진다는 것을 한 줄로 보일 수 있습니다.

<br>

- $$ \log p_{\theta'}(\mathbf{x}) \; \geq \; \text{ELBO}(\theta') \; > \; \text{ELBO}(\theta) \; = \; \log p_\theta(\mathbf{x}) $$

<br>

- 첫 부등호는 식 (5.8)에서 KL이 0 이상이라는 것, 둘째 부등호는 ELBO를 키웠다는 것, 마지막 등호는 처음에 KL이 0이었다는 것입니다. KL이 정확히 0이 아니더라도, 남은 KL보다 ELBO를 더 많이 키우면 같은 논리로 좌변이 커집니다. 이것은 EM 알고리즘이 반복할 때마다 likelihood를 떨어뜨리지 않는다는 증명과 같은 논리입니다. E-step이 KL을 0으로 만드는 일, M-step이 $$ \theta $$ 로 ELBO를 키우는 일에 해당합니다.

<br>

#### **KL을 계산할 수 없는데 어떻게 줄이는가 : Variational Inference**

<br>

- 식 (5.8)의 좌변에는 $$ q $$ 가 없습니다. 그래서 $$ \theta $$ 를 고정하고 $$ q $$ 만 바꾸면 **ELBO와 KL의 합이 일정합니다.** 위의 첫 번째 표가 바로 그 모습입니다. 한쪽이 늘어난 만큼 다른 쪽이 정확히 줄어듭니다.

<br>

- $$ \arg \min_{q} \; D_{\mathrm{KL}} \left( q(\mathbf{z} \mid \mathbf{x}) \parallel p_\theta(\mathbf{z} \mid \mathbf{x}) \right) = \arg \max_{q} \; \text{ELBO} $$

<br>

- 계산할 수 없는 KL을 줄이는 대신, 계산할 수 있는 ELBO를 키우면 됩니다. 이렇게 구하기 어려운 posterior를 직접 계산하지 않고, 다루기 쉬운 분포를 하나 두고 그것을 최적화해서 가까이 가져가는 방법을 `Variational Inference` 라고 합니다. variational은 숫자가 아니라 **함수(여기서는 분포)를 바꿔 가며 최적값을 찾는다**는 뜻이고, VAE의 V가 여기에서 왔습니다.
- 그러면 $$ q $$ 는 무엇으로 표현할까요? posterior는 이미지마다 다릅니다. 숫자 2의 이미지와 7의 이미지는 서로 다른 $$ \mathbf{z} $$ 에서 나왔을 것이기 때문입니다. 이미지마다 $$ q $$ 를 따로 최적화하면 이미지 수만큼 최적화 문제를 풀어야 하고, 새 이미지가 들어올 때마다 처음부터 다시 풀어야 합니다. 그래서 **$$ \mathbf{x} $$ 를 넣으면 그 이미지의 $$ q $$ 를 바로 내놓는 신경망**을 하나 학습합니다. 파라미터를 $$ \phi $$ 로 쓰고 $$ q_\phi(\mathbf{z} \mid \mathbf{x}) $$ 로 표기합니다. 이것이 `encoder` 입니다.
- 정리하면 ELBO 하나를 두 신경망이 함께 키웁니다. 같은 값을 키우지만 두 방향의 의미가 다릅니다.
    - $$ \phi $$ (encoder) : 좌변은 그대로 두고 KL을 줄입니다. ELBO가 좌변에 가까이 붙습니다.
    - $$ \theta $$ (decoder) : 가까이 붙은 ELBO를 밀어 올려 좌변을 키웁니다.
- 실제 학습에서는 둘을 번갈아 끝까지 최적화하지 않고 gradient 한 번에 같이 갱신합니다. 또 $$ q_\phi $$ 를 축마다 독립인 가우시안으로 두므로, 5.4절 그림의 주황 영역처럼 기울어진 posterior는 정확히 흉내 낼 수 없습니다. 그래서 KL이 완전히 0이 되지는 않으며, VAE가 키우는 것은 어디까지나 좌변의 **하한**입니다.

<br>

### **5.6. ELBO 전개 : Reconstruction과 Regularization**

<br>

- ELBO 안의 $$ p_\theta(\mathbf{x}, \mathbf{z}) $$ 를 $$ p_\theta(\mathbf{x} \mid \mathbf{z}) \, p(\mathbf{z}) $$ 로 쪼개고 log를 나눕니다.

<br>

- $$ \begin{aligned} \text{ELBO} & = \int q_\phi(\mathbf{z} \mid \mathbf{x}) \, \log \frac{p_\theta(\mathbf{x} \mid \mathbf{z}) \, p(\mathbf{z})}{q_\phi(\mathbf{z} \mid \mathbf{x})} \, d\mathbf{z} \\ & = \int q_\phi(\mathbf{z} \mid \mathbf{x}) \, \log p_\theta(\mathbf{x} \mid \mathbf{z}) \, d\mathbf{z} - \int q_\phi(\mathbf{z} \mid \mathbf{x}) \, \log \frac{q_\phi(\mathbf{z} \mid \mathbf{x})}{p(\mathbf{z})} \, d\mathbf{z} \end{aligned} $$

<br>

- 둘째 줄에서 $$ p(\mathbf{z}) / q_\phi $$ 를 뒤집으면서 부호가 마이너스로 바뀌었습니다. 뒤의 적분은 다시 KL이므로 다음과 같습니다.

<br>

- $$ \text{ELBO} = \mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})} \left[ \log p_\theta(\mathbf{x} \mid \mathbf{z}) \right] - D_{\mathrm{KL}} \left( q_\phi(\mathbf{z} \mid \mathbf{x}) \parallel p(\mathbf{z}) \right) \tag{5.9} $$

<br>

- 식 (5.8)의 KL과 헷갈리기 쉽습니다. (5.8)의 KL은 **posterior** $$ p_\theta(\mathbf{z} \mid \mathbf{x}) $$ 와의 거리라서 계산할 수 없고, (5.9)의 KL은 **prior** $$ p(\mathbf{z}) $$ 와의 거리라서 계산할 수 있습니다.
- Loss는 $$ -\text{ELBO} $$ 이고 두 항으로 나뉩니다.
    - **Reconstruction error** $$ -\mathbb{E}_{q_\phi} [\log p_\theta(\mathbf{x} \mid \mathbf{z})] $$ : encoder가 고른 $$ \mathbf{z} $$ 로 decoder가 $$ \mathbf{x} $$ 를 얼마나 못 복원하는가.
    - **Regularization** $$ D_{\mathrm{KL}}(q_\phi \parallel p) $$ : encoder가 만드는 $$ \mathbf{z} $$ 의 분포를 prior $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 근처에 붙잡아 두는 힘.

<br>

- 두 항이 서로 당기는 모습도 날씨 예에서 보입니다.

<br>

| $$ q(\text{비}) $$ | Reconstruction error | Regularization | 합 ($$ -\text{ELBO} $$) |
| --- | --- | --- | --- |
| 0.30 (prior와 같게) | 1.643 | **0** | 1.643 |
| 0.60 | 0.984 | 0.192 | 1.176 |
| 0.794 (posterior와 같게) | 0.558 | 0.521 | **1.079** |
| 1.00 (비라고 확신) | **0.105** | 1.204 | 1.309 |

<br>

- prior를 그대로 쓰면 regularization은 0이지만 관측을 잘 설명하지 못합니다. 반대로 "젖었으니 무조건 비" 라고 하면 관측은 가장 잘 설명하지만 prior에서 너무 멀어집니다. **둘의 합이 가장 작은 곳이 posterior**입니다. 관측과 prior를 가장 알맞게 섞은 답이 posterior라는 베이즈 정리의 뜻이 loss의 두 항으로 나타난 것입니다.

<br>

#### **Reconstruction error : 가정한 분포가 loss를 정한다**

<br>

- 기댓값은 5.4절과 같이 Monte Carlo로 근사합니다. 이번에는 $$ \mathbf{z} $$ 를 prior가 아니라 $$ q_\phi(\mathbf{z} \mid \mathbf{x}) $$ 에서 뽑습니다.

<br>

- $$ \begin{aligned} -\mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})} \left[ \log p_\theta(\mathbf{x} \mid \mathbf{z}) \right] & \approx -\frac{1}{L} \sum_{l=1}^{L} \log p_\theta(\mathbf{x} \mid \mathbf{z}^{(l)}), \qquad \mathbf{z}^{(l)} \sim q_\phi(\mathbf{z} \mid \mathbf{x}) \\ & \; \xrightarrow{\; L = 1 \;} \; -\log p \big( \mathbf{x} \mid f_\theta(\mathbf{z}^{(1)}) \big) \end{aligned} $$

<br>

- **$$ L = 1 $$ 로 충분한 이유**는 두 가지입니다. 첫째, encoder가 이미 알맞은 $$ \mathbf{z} $$ 를 골라 주므로 5.4절처럼 32개 중 하나만 쓸모 있는 일이 없습니다. 둘째, 한 개만 뽑아도 추정에 치우침이 없고, 남는 흔들림은 batch 안의 많은 이미지와 수많은 iteration에 걸쳐 평균됩니다. VAE 논문도 batch가 100 정도로 충분히 크면 $$ L = 1 $$ 을 쓸 수 있다고 적고 있습니다. 5.4절에서는 log 안에 평균이 있어서 $$ L $$ 이 작으면 값이 치우쳤지만, 여기서는 **log가 평균 안에 있어서** 그 문제도 없습니다.
- 이제 $$ p(\mathbf{x} \mid f_\theta(\mathbf{z})) $$ 를 무엇으로 가정하느냐에 따라 loss가 정해집니다. 3장의 원리를 그대로 적용하면 됩니다. 픽셀끼리는 $$ \mathbf{z} $$ 가 주어졌을 때 독립으로 둡니다.
- **가우시안으로 가정하면** decoder 출력은 평균 $$ \boldsymbol{\mu}_\theta = f_\theta(\mathbf{z}) $$ 이고, MSE가 나옵니다.

<br>

- $$ \begin{aligned} -\log \prod_{i=1}^{D} \mathcal{N}(x_i; \, \mu_{\theta, i}, \, \sigma_x^2) & = -\sum_{i=1}^{D} \log \left[ \frac{1}{\sqrt{2 \pi \sigma_x^2}} \exp \left( -\frac{(x_i - \mu_{\theta, i})^2}{2 \sigma_x^2} \right) \right] \\ & = \sum_{i=1}^{D} \left[ \frac{1}{2} \log (2 \pi \sigma_x^2) + \frac{(x_i - \mu_{\theta, i})^2}{2 \sigma_x^2} \right] = \frac{1}{2 \sigma_x^2} \lVert \mathbf{x} - \boldsymbol{\mu}_\theta \rVert^2 + \text{const} \end{aligned} $$

<br>

- $$ \sigma_x $$ 를 학습하지 않더라도 **앞의 계수 $$ 1 / (2 \sigma_x^2) $$ 는 버리면 안 됩니다.** 3장에서는 loss가 한 항뿐이라 계수를 버려도 최적해가 같았지만, 여기서는 regularization과의 **비율**을 정하기 때문입니다. $$ \sigma_x $$ 를 작게 두면 복원을, 크게 두면 prior에 맞추는 것을 더 중요하게 봅니다. 계수 없이 제곱 오차의 합과 KL을 그냥 더한 코드는 $$ \sigma_x^2 = 1/2 $$ 로 가정한 것이고, 픽셀에 대해 합 대신 평균을 내면 $$ \sigma_x^2 = D / 2 $$ 라는 매우 큰 분산을 가정한 셈이라 복원이 심하게 흐려집니다.
- **베르누이로 가정하면** decoder 출력은 픽셀이 1일 확률 $$ q_{\theta, i} $$ 이고, BCE가 나옵니다.

<br>

- $$ -\log \prod_{i=1}^{D} q_{\theta, i}^{\, x_i}(1 - q_{\theta, i})^{1 - x_i} = \sum_{i=1}^{D} \left[ -x_i \log q_{\theta, i} - (1 - x_i) \log (1 - q_{\theta, i}) \right] $$

<br>

- 3장에서는 레이블이 0 또는 1이라 자연스러웠지만, 여기서는 **이상한 점**이 있습니다. 픽셀 값은 0과 1 사이의 실수입니다. 베르누이 분포는 0과 1 두 값만 나오는 분포이므로, $$ x_i = 0.3 $$ 을 넣은 $$ q^{0.3}(1 - q)^{0.7} $$ 은 확률이 아닙니다. 그런데도 많은 VAE 코드가 BCE를 씁니다. 괜찮은 걸까요?

<br>

- **loss로는 쓸 수 있습니다.** BCE를 $$ q $$ 로 미분하면 $$ -\frac{x_i}{q} + \frac{1 - x_i}{1 - q} = \frac{q - x_i}{q(1 - q)} $$ 이므로 $$ x_i $$ 가 실수여도 $$ q = x_i $$ 에서 최소입니다. 복원하려는 방향은 맞습니다.
- **하지만 likelihood는 아닙니다.** 확률 밀도라면 $$ x $$ 를 0부터 1까지 적분했을 때 1이어야 하는데 그렇지 않습니다. 직접 적분해 보겠습니다. 비율을 $$ r = q / (1 - q) $$ 로 두면,

<br>

- $$ \int_0^1 q^{x}(1 - q)^{1 - x} \, dx = (1 - q) \int_0^1 r^{x} \, dx = (1 - q) \cdot \frac{r - 1}{\log r} = \frac{2 q - 1}{\log \frac{q}{1 - q}} \qquad (q \neq 0.5) $$

<br>

- $$ q $$ 에 따라 값이 달라지는 1이 아닌 수입니다. 이 값으로 나눠서 적분이 1이 되게 고친 분포를 `Continuous Bernoulli` 라고 합니다. 출력이 더 이상 확률이 아니므로 기호를 $$ \lambda $$ 로 바꿔 쓰겠습니다.

<br>

- $$ p(x \mid \lambda) = C(\lambda) \, \lambda^{x}(1 - \lambda)^{1 - x}, \qquad C(\lambda) = \frac{1}{2 \lambda - 1} \log \frac{\lambda}{1 - \lambda} \; \; (\lambda \neq 0.5), \quad C(0.5) = 2 $$

<br>

- loss에는 $$ -\log C(\lambda) $$ 한 항이 더 붙을 뿐이지만 **학습되는 출력의 의미가 달라집니다.** 이 분포의 평균은 $$ \lambda $$ 가 아니라 $$ \mu(\lambda) = \frac{\lambda}{2 \lambda - 1} - \frac{1}{\log \frac{\lambda}{1 - \lambda}} $$ 이고, likelihood를 가장 크게 하는 조건은 $$ \lambda = x_i $$ 가 아니라 **평균이 데이터와 같은** $$ \mu(\lambda) = x_i $$ 입니다. 예를 들어 $$ x_i = 0.8 $$ 을 맞히려면 $$ \lambda = 0.99 $$ 이 나와야 합니다. 그래서 $$ \lambda $$ 는 0이나 1 쪽으로 더 밀립니다.
- 손글씨 숫자에서 decoder의 분포만 바꿔 학습해 보았습니다($$ \mathbf{z} $$ 8차원, seed를 바꿔 세 번 학습한 평균). 첫 행은 두 모델을 모두 올바르게 정규화한 밀도로 계산한 값입니다.

<br>

| | BCE로 학습 | Continuous Bernoulli로 학습 |
| --- | --- | --- |
| 테스트 log-likelihood (높을수록 좋음) | 66.6 | **87.8** |
| 복원 제곱 오차 (평균 이미지 기준, 낮을수록 좋음) | 1.34 | **1.05** |
| 생성 결과 중 회색 픽셀(0.1~0.9) 비율, 출력 그대로 | 49% | 13% |
| 생성 결과 중 회색 픽셀(0.1~0.9) 비율, 평균으로 바꿔서 | - | 49% |

<br>

- 정규화 상수를 넣은 쪽이 likelihood도 높고 복원도 좋았습니다. 셋째 행을 보면 $$ \lambda $$ 를 그대로 그림으로 그렸을 때 회색이 확 줄어서 훨씬 또렷해 보입니다(실제 데이터의 회색 비율은 35%입니다). 다만 넷째 행처럼 평균 $$ \mu(\lambda) $$ 로 바꾸면 BCE와 비슷하게 돌아오므로, **또렷해 보이는 것의 상당 부분은 무엇을 그림으로 그렸느냐의 차이**입니다. 두 모델의 결과를 비교할 때는 같은 것끼리 비교해야 합니다.
- 정리하면, 결과 이미지만 필요하면 BCE도 쓸 만합니다. 모델끼리 likelihood를 비교하거나 KL 항과의 균형이 중요하다면 가우시안이나 Continuous Bernoulli처럼 **실수 픽셀에 맞는 분포**를 가정해야 합니다.

<br>

#### **Regularization : 닫힌 형태로 계산하기**

<br>

- encoder $$ g_\phi $$ 가 $$ (\boldsymbol{\mu}_\phi, \boldsymbol{\sigma}_\phi) $$ 를 출력하고, 축마다 독립인 가우시안 $$ q_\phi(\mathbf{z} \mid \mathbf{x}) = \prod_{i=1}^{d} \mathcal{N}(z_i; \mu_{\phi, i}, \sigma_{\phi, i}^2) $$ 로 둡니다. prior도 $$ p(\mathbf{z}) = \prod_{i=1}^{d} \mathcal{N}(z_i; 0, 1) $$ 로 축마다 독립입니다. 두 분포가 모두 곱이면 log를 씌웠을 때 합이 되므로 **KL도 축별 KL의 합**이 됩니다.

<br>

- $$ D_{\mathrm{KL}} \left( q_\phi \parallel p \right) = \mathbb{E}_{q_\phi} \left[ \log \frac{\prod_i \mathcal{N}(z_i; \mu_{\phi, i}, \sigma_{\phi, i}^2)}{\prod_i \mathcal{N}(z_i; 0, 1)} \right] = \sum_{i=1}^{d} \mathbb{E}_{z_i} \left[ \log \frac{\mathcal{N}(z_i; \mu_{\phi, i}, \sigma_{\phi, i}^2)}{\mathcal{N}(z_i; 0, 1)} \right] $$

<br>

- $$ i $$ 번째 항은 $$ z_i $$ 만의 함수이므로 나머지 축은 적분하면 1이 되어 사라집니다. 이제 한 축만 계산하면 됩니다. 두 밀도의 $$ 1/\sqrt{2\pi} $$ 는 약분됩니다.

<br>

- $$ \begin{aligned} D_{\mathrm{KL}} \left( \mathcal{N}(\mu, \sigma^2) \parallel \mathcal{N}(0, 1) \right) & = \mathbb{E}_{z \sim \mathcal{N}(\mu, \sigma^2)} \left[ - \frac{1}{2} \log \sigma^2 - \frac{(z - \mu)^2}{2 \sigma^2} + \frac{z^2}{2} \right] \\ & = -\frac{1}{2} \log \sigma^2 - \frac{1}{2} + \frac{\mu^2 + \sigma^2}{2} \\ & = \frac{1}{2} \left( \mu^2 + \sigma^2 - \log \sigma^2 - 1 \right) \end{aligned} \tag{5.10} $$

<br>

- 두 번째 줄에서 분산의 정의 $$ \mathbb{E} [(z - \mu)^2] = \sigma^2 $$ 와 $$ \mathbb{E} [z^2] = \mathrm{Var}(z) + (\mathbb{E}[z])^2 = \sigma^2 + \mu^2 $$ 를 사용했습니다. 적분도 샘플링도 필요 없이 encoder 출력만으로 계산됩니다.
- 항별로 보면 하는 일이 분명합니다. $$ \mu^2 $$ 은 평균을 0으로 당깁니다. $$ \sigma^2 - \log \sigma^2 - 1 $$ 은 미분하면 $$ 1 - 1/\sigma^2 $$ (변수는 $$ \sigma^2 $$) 이므로 $$ \sigma = 1 $$ 에서 최소이고, $$ \sigma $$ 가 0으로 줄어들면 $$ -\log \sigma^2 $$ 이 무한히 커져서 막습니다. 즉 **encoder가 $$ \mathbf{z} $$ 를 한 점으로 확정해 버리는 것(AE가 되는 것)을 이 항이 막아 줍니다.** $$ \mu = 0, \sigma = 1 $$ 일 때 최솟값 0을 가집니다.

<br>

#### **최종 loss와 세 가지 가정**

<br>

- 두 항을 더하면 이미지 한 장의 loss가 완성됩니다. 가우시안 decoder 기준입니다.

<br>

- $$ \mathcal{L}(\theta, \phi; \mathbf{x}) = \frac{1}{2 \sigma_x^2} \sum_{i=1}^{D} (x_i - \mu_{\theta, i})^2 + \frac{1}{2} \sum_{j=1}^{d} \left( \mu_{\phi, j}^2 + \sigma_{\phi, j}^2 - \log \sigma_{\phi, j}^2 - 1 \right) \tag{5.11} $$

<br>

- 여기까지 오면서 분포에 대한 가정을 세 번 했습니다. 셋 다 계산을 쉽게 하려고 고른 것이고, 바꾸면 loss의 모양도 바뀝니다.
    - decoder : $$ \mathbf{z} $$ 가 주어지면 픽셀끼리 독립이고 가우시안(또는 베르누이)이다.
    - encoder : $$ \mathbf{x} $$ 가 주어지면 $$ \mathbf{z} $$ 의 축끼리 독립이고 가우시안이다.
    - prior : $$ \mathbf{z} $$ 는 표준 가우시안이다.

<br>

### **5.7. Reparameterization trick**

<br>

- 식 (5.11)을 코드로 옮기려면 한 가지가 남았습니다. decoder에는 $$ \mathbf{z} \sim q_\phi(\mathbf{z} \mid \mathbf{x}) $$ 로 **샘플링된** 값을 넣어야 하는데, "뽑는다" 는 동작은 미분할 수 없습니다. $$ \mathbf{z} $$ 를 난수 생성기가 내놓은 숫자로만 보면 $$ \partial \mathbf{z} / \partial \boldsymbol{\mu}_\phi $$ 가 정의되지 않아, reconstruction error의 gradient가 decoder에서 멈추고 encoder까지 가지 못합니다.
- 해결책은 **무작위성을 밖으로 빼내는 것**입니다.

<br>

- $$ \mathbf{z} = \boldsymbol{\mu}_\phi + \boldsymbol{\sigma}_\phi \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \tag{5.12} $$

<br>

- $$ \boldsymbol{\epsilon} $$ 에 상수를 곱하고 더했으므로 $$ z_i $$ 는 여전히 가우시안이고, 평균은 $$ \mu_{\phi, i} + \sigma_{\phi, i} \cdot 0 = \mu_{\phi, i} $$, 분산은 $$ \sigma_{\phi, i}^2 \cdot 1 = \sigma_{\phi, i}^2 $$ 입니다. 즉 $$ q_\phi(\mathbf{z} \mid \mathbf{x}) $$ 에서 뽑은 것과 **분포가 똑같습니다.** 달라진 것은 계산 순서입니다. 이제 $$ \boldsymbol{\epsilon} $$ 은 입력 데이터처럼 밖에서 주어지는 값이고, $$ \mathbf{z} $$ 는 $$ \boldsymbol{\mu}_\phi $$ 와 $$ \boldsymbol{\sigma}_\phi $$ 의 평범한 함수입니다.

<br>

- $$ \frac{\partial z_i}{\partial \mu_{\phi, i}} = 1, \qquad \frac{\partial z_i}{\partial \sigma_{\phi, i}} = \epsilon_i $$

<br>

- 기댓값으로 쓰면 더 분명합니다. 원래는 미분하려는 $$ \phi $$ 가 기댓값의 **분포** 안에 있어서 미분을 안으로 넣을 수 없었는데, 바꿔 쓰면 분포에서 $$ \phi $$ 가 사라져 미분이 안으로 들어갑니다.

<br>

- $$ \nabla_\phi \, \mathbb{E}_{\mathbf{z} \sim q_\phi} [f(\mathbf{z})] = \nabla_\phi \, \mathbb{E}_{\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})} [f(\boldsymbol{\mu}_\phi + \boldsymbol{\sigma}_\phi \odot \boldsymbol{\epsilon})] = \mathbb{E}_{\boldsymbol{\epsilon}} \left[ \nabla_\phi \, f(\boldsymbol{\mu}_\phi + \boldsymbol{\sigma}_\phi \odot \boldsymbol{\epsilon}) \right] $$

<br>

- 이 방법만 있는 것은 아닙니다. $$ \nabla_\phi q_\phi = q_\phi \nabla_\phi \log q_\phi $$ 를 이용하면 $$ \nabla_\phi \mathbb{E}_{q_\phi}[f] = \mathbb{E}_{q_\phi}[f(\mathbf{z}) \, \nabla_\phi \log q_\phi(\mathbf{z})] $$ 로도 구할 수 있습니다(score function estimator, 강화학습의 REINFORCE). 두 방법은 평균이 같지만 흔들리는 정도가 다릅니다. $$ z \sim \mathcal{N}(\mu, 1) $$, $$ f(z) = z^2 $$, $$ \mu = 2 $$ 에서 표본 100만 개로 비교했습니다. 정답은 $$ \frac{d}{d\mu}(\mu^2 + 1) = 4 $$ 입니다.

<br>

| gradient 추정 방법 | 표본 하나의 값 | 평균 | 표준편차 |
| --- | --- | --- | --- |
| Reparameterization | $$ 2(\mu + \epsilon) $$ | 4.00 | **2.00** |
| Score function | $$ (\mu + \epsilon)^2 \, \epsilon $$ | 4.01 | 9.34 |

<br>

- 둘 다 맞는 값을 가리키지만, 표준편차가 약 4.7배이므로 같은 정확도를 얻으려면 표본이 약 22배 필요합니다. $$ L = 1 $$ 로 학습할 수 있는 데에는 이 차이도 큰 몫을 합니다. reparameterization은 $$ f $$ 의 기울기(어느 쪽으로 가면 좋아지는지)를 직접 쓰지만, score function은 $$ f $$ 의 값(얼마나 좋았는지)만 쓰기 때문입니다.
- **diffusion에서도 같은 식이 그대로 나옵니다.** 6장의 $$ \mathbf{x}_t = \sqrt{\bar{\alpha}_t} \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon} $$ 가 바로 식 (5.12)의 형태입니다.

<br>

- 이제 VAE의 전체 구조가 완성되었습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ae/vae_structure.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

```python
def vae_loss(x, encoder, decoder, sigma_x=0.2):
    mu, logvar = encoder(x).chunk(2, dim=-1)   # g_phi(x), log 분산을 출력 (분산은 항상 양수)
    eps = torch.randn_like(mu)                 # 무작위성은 여기에만 있음
    z = mu + (0.5 * logvar).exp() * eps        # 식 (5.12)
    x_hat = decoder(z)                         # f_theta(z)
    # 식 (5.11) 첫 항 (상수 생략)
    recon = ((x - x_hat) ** 2).sum(-1) / (2 * sigma_x ** 2)
    # 식 (5.11) 둘째 항 = 식 (5.10)
    kl = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(-1)
    return (recon + kl).mean()
```

<br>

### **5.8. encoder와 decoder를 꼭 같이 학습해야 하는가**

<br>

- 식 (5.11)을 보면 한 가지 의문이 생깁니다. 첫 항은 decoder의 출력으로, 둘째 항은 encoder의 출력으로 이루어져 있습니다. 그러면 둘을 따로 학습해도 되지 않을까요? 게다가 생성할 때는 encoder를 버리고 decoder만 씁니다.
- 그렇지 않습니다. **첫 항에도 encoder가 들어 있습니다.** decoder에 들어가는 $$ \mathbf{z} = \boldsymbol{\mu}_\phi + \boldsymbol{\sigma}_\phi \odot \boldsymbol{\epsilon} $$ 을 encoder가 만들기 때문입니다. 둘째 항만으로 encoder를 먼저 학습하면 어떻게 되는지 직접 해 보겠습니다. 손글씨 숫자, 2차원 $$ \mathbf{z} $$, 같은 크기의 네트워크로 세 가지를 학습했습니다.
    - **AE** : 복원 오차만으로 학습 ($$ \mathbf{z} = \boldsymbol{\mu}_\phi $$)
    - **VAE** : 식 (5.11) 그대로 encoder와 decoder를 함께 학습
    - **KL만 먼저** : encoder를 KL 항만으로 먼저 학습해 고정한 뒤, decoder를 복원 오차로 학습

<br>
<center><img src="../assets/img/dl/concept/diffusion/ae/vae_latent_compare.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 윗줄은 테스트 영상 450장이 놓인 $$ \mathbf{z} $$ 의 위치이고(글자는 정답 숫자), 주황 원은 $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 의 95%가 들어가는 범위입니다. **AE만 축의 범위가 훨씬 넓다는 점**에 주의해 주세요. 아랫줄은 $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 에서 뽑은 $$ \mathbf{z} $$ 를 각 decoder에 넣은 결과입니다.

<br>

| 세 번 학습한 평균 | AE | VAE | KL만 먼저 |
| --- | --- | --- | --- |
| 복원 제곱 오차, 학습 영상 | **1.15** | 1.27 | - |
| 복원 제곱 오차, 테스트 영상 | 2.29 | **2.00** | 4.74 |
| 95% 원 밖에 놓인 테스트 영상 | 81% | 9% | 5% |
| $$ \mathbf{z} $$ 로 숫자를 맞힌 비율 (5-NN) | 83% | **87%** | 12% |
| 생성 5,000장 중 비율이 1%도 안 되는 숫자의 개수 | 2~6개 | **0개** | 9개 |

<br>

- 생성된 영상이 어떤 숫자인지는 학습 영상으로 만든 분류기(테스트 정확도 98%)로 셌습니다. 하나씩 보겠습니다.
- **AE는 복원은 잘하지만 생성에는 맞지 않습니다.** 복원만 놓고 보면 AE와 VAE는 비슷합니다. 학습 영상에서는 AE가, 처음 보는 테스트 영상에서는 VAE가 조금 나았습니다. 하지만 AE는 $$ \mathbf{z} $$ 를 어디에 두든 벌이 없으므로 원점에서 멀리, 넓게 퍼져 있습니다. $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 에서 뽑으면 넓은 공간의 한구석만 보게 됩니다. 그림에서도 같은 숫자가 반복되고, 학습할 때마다 두 개에서 여섯 개의 숫자가 거의 나오지 않았습니다. 4.6절에서 말로 설명한 문제를 숫자로 확인한 것입니다.
- **VAE는 $$ \mathbf{z} $$ 가 원 안에 모이면서도 숫자끼리 나뉘어 있습니다.** 모든 숫자가 6~15% 사이로 고르게 생성됩니다. KL은 모든 이미지의 $$ \mathbf{z} $$ 를 원점으로 모으려고 하는데 왜 섞이지 않을까요? 복원 오차가 encoder에도 전해지기 때문입니다. 2와 7의 $$ \mathbf{z} $$ 가 겹치면 decoder가 구분할 수 없어 복원 오차가 커지므로, encoder는 둘을 떼어 놓습니다. **모으는 힘과 떼어 놓는 힘이 균형을 이룬 결과**가 이 그림입니다.
- **KL만으로 먼저 학습한 encoder는 쓸모가 없습니다.** KL을 0으로 만드는 가장 쉬운 방법은 어떤 이미지가 들어와도 $$ \boldsymbol{\mu}_\phi = \mathbf{0} $$, $$ \boldsymbol{\sigma}_\phi = \mathbf{1} $$ 을 내놓는 것입니다. 실제로 그렇게 되었습니다(KL이 $$ 10^{-5} $$ 이하). $$ \mathbf{z} $$ 에 이미지의 정보가 하나도 없으니 숫자를 맞힌 비율이 찍은 것과 같은 12%이고, decoder는 입력과 상관없이 전체 평균 이미지 하나만 내놓습니다. VAE를 학습할 때 KL이 너무 강하면 비슷한 일이 생기는데, 이를 `posterior collapse` 라고 합니다.

<br>

- 이제 5.1절에서 했던 말, "VAE에서 encoder는 decoder를 가르치기 위해 있다" 의 의미가 분명해집니다. **학습할 때는 encoder가 고른 $$ \mathbf{z} $$ 로, 생성할 때는 prior에서 뽑은 $$ \mathbf{z} $$ 로** decoder를 씁니다. 학습 때와 테스트 때의 입력이 다르면 보통은 문제가 되는데, KL 항이 두 분포를 가깝게 묶어 두어서 이 차이가 커지지 않게 막아 줍니다. 5.4절의 "decoder만 학습하기" 와 비교하면, 목표($$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 에서 뽑아 좋은 이미지를 만드는 decoder)는 같고 **$$ \mathbf{z} $$ 를 무작위로 뽑아 요행을 기다리느냐, encoder가 골라 주느냐**가 다릅니다.

<br>

### **5.9. VAE 정리와 남은 문제**

<br>

| | AE | VAE |
| --- | --- | --- |
| 목적 | 압축과 복원 | 생성 |
| encoder 출력 | 점 $$ \mathbf{z} $$ | 분포 $$ (\boldsymbol{\mu}_\phi, \boldsymbol{\sigma}_\phi) $$ |
| loss | 복원 오차 | 복원 오차 + KL ($$ = -\text{ELBO} $$) |
| $$ \mathbf{z} $$ 의 분포 | 학습이 끝나 봐야 앎 | $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 근처 |
| 생성할 때 | 어디서 뽑아야 할지 모름 | $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 에서 뽑고 decoder만 사용 |

<br>

- 겉모습만 보면 VAE는 AE에 reparameterization과 KL 항을 더한 것입니다. 하지만 그 두 가지는 갑자기 끼워 넣은 것이 아니라, $$ p_\theta(\mathbf{x}) $$ 를 $$ p_{\text{data}}(\mathbf{x}) $$ 에 맞추겠다는 목표 하나에서 차례로 따라 나온 결과입니다.
- 그래도 남은 문제가 있습니다. VAE의 decoder는 단순한 가우시안 노이즈를 복잡한 이미지로 바꾸는 일을 **함수 하나, 한 번의 통과**로 해내야 합니다. 이 변환이 어렵다 보니 decoder는 여러 가능성을 평균 낸 흐릿한 이미지를 내놓기 쉽습니다. 이 어려운 변환을 **작은 변환 여러 개로 쪼개면** 각 단계는 훨씬 쉬워집니다. 이것이 diffusion의 아이디어입니다.

<br>

## **6. DDPM의 forward process**

<br>

- 논문 설명 영상 : Denoising Diffusion Probabilistic Models

<br>
<center><iframe src="https://www.youtube.com/embed/G1HByXLoZ0g" title="Denoising Diffusion Probabilistic Models" width="800" height="450" style="border:0; max-width:100%;" allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen loading="lazy"></iframe></center>
<br>

<br>
<center><img src="../assets/img/dl/concept/diffusion/ddpm_forward_reverse.png" alt="Drawing" style="width: 800px;"/></center>
<br>

- 위 그림은 도로 영상 한 장이 노이즈가 되는 과정입니다. $$ \mathbf{x}_{t-1} $$ 과 $$ \mathbf{x}_t $$ 의 차이가 보이도록 한 step의 노이즈를 실제 학습에서보다 크게 그렸습니다.
- 원본 $$ \mathbf{x}_0 $$ 에 노이즈를 조금씩 $$ T $$ 번 더하면 마지막 $$ \mathbf{x}_T $$ 는 $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 를 따르는 순수한 노이즈가 됩니다. 이 방향(빨간색)을 `forward process` $$ q $$ 라고 하며 **학습하지 않는 고정된 과정**입니다.
- 반대 방향(파란색)으로 노이즈를 조금씩 걷어내는 `reverse process` $$ p_\theta $$ 를 학습하는 것이 목표입니다. 노이즈가 퍼져 나가는(diffuse) 과정을 거꾸로 되돌리며 노이즈를 걷어낸다는 뜻에서 `DDPM(Denoising Diffusion Probabilistic Models)` 이라고 부릅니다.
- VAE와 대응시키면 VAE의 $$ \mathbf{x} $$ 가 diffusion의 $$ \mathbf{x}_0 $$, VAE의 $$ \mathbf{z} $$ 가 diffusion의 $$ \mathbf{x}_{1:T} $$ 입니다. 차이는 두 가지입니다.
    - latent가 데이터와 **같은 차원**입니다.
    - encoder에 해당하는 $$ q $$ 를 **학습하지 않습니다.**

<br>

### **6.1. 한 step의 정의**

<br>

- forward process의 한 step은 다음과 같이 정의합니다.

<br>

- $$ \begin{aligned} q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) & = \mathcal{N} \left( \mathbf{x}_t; \sqrt{1 - \beta_t} \, \mathbf{x}_{t-1}, \beta_t \mathbf{I} \right) \\ \Leftrightarrow \quad \mathbf{x}_t & = \sqrt{\alpha_t} \, \mathbf{x}_{t-1} + \sqrt{\beta_t} \, \boldsymbol{\epsilon}_t, \quad \boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \end{aligned} \tag{6.1} $$

<br>

- 노이즈만 더하지 않고 $$ \mathbf{x}_{t-1} $$ 에 $$ \sqrt{1 - \beta_t} $$ 를 곱하는 이유는 **분산을 유지하기 위해서**입니다. $$ \mathbf{x}_{t-1} $$ 의 각 원소 분산이 1이라면 $$ \mathrm{Var}(x_{t, i}) = \alpha_t \cdot 1 + \beta_t = 1 $$ 이 되어 step을 거듭해도 값의 크기가 커지지 않습니다. 곱하지 않고 노이즈만 계속 더하면 분산이 $$ 1 + \sum \beta_t $$ 로 계속 커집니다.
- 또한 $$ \sqrt{\alpha_t} < 1 $$ 을 계속 곱하므로 원본의 흔적은 점점 사라지고, 결국 $$ \mathbf{x}_\infty \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 가 됩니다.
- DDPM 논문은 $$ T = 1000 $$, $$ \beta_t $$ 를 $$ 10^{-4} $$ 부터 $$ 0.02 $$ 까지 선형으로 증가시키는 schedule을 사용합니다. 이 글의 예제는 이 linear schedule과 8.5절의 cosine schedule을 함께 사용합니다.

<br>

### **6.2. 임의의 t로 한 번에 점프하기**

<br>

- 식 (6.1)을 $$ t $$ 번 반복하지 않고 $$ \mathbf{x}_0 $$ 에서 $$ \mathbf{x}_t $$ 로 한 번에 갈 수 있다는 것이 DDPM 학습을 빠르게 만드는 핵심입니다. 먼저 세 step만 직접 펼쳐 보겠습니다. 식 (6.1)에 $$ \mathbf{x}_2 $$, $$ \mathbf{x}_1 $$ 을 차례로 대입합니다.

<br>

- $$ \begin{aligned} \mathbf{x}_3 & = \sqrt{\alpha_3} \, \mathbf{x}_2 + \sqrt{1 - \alpha_3} \, \boldsymbol{\epsilon}_3 \\ & = \sqrt{\alpha_3 \alpha_2} \, \mathbf{x}_1 + \sqrt{\alpha_3(1 - \alpha_2)} \, \boldsymbol{\epsilon}_2 + \sqrt{1 - \alpha_3} \, \boldsymbol{\epsilon}_3 \\ & = \sqrt{\alpha_3 \alpha_2 \alpha_1} \, \mathbf{x}_0 + \sqrt{\alpha_3 \alpha_2(1 - \alpha_1)} \, \boldsymbol{\epsilon}_1 + \sqrt{\alpha_3(1 - \alpha_2)} \, \boldsymbol{\epsilon}_2 + \sqrt{1 - \alpha_3} \, \boldsymbol{\epsilon}_3 \end{aligned} $$

<br>

- $$ \boldsymbol{\epsilon}_1, \boldsymbol{\epsilon}_2, \boldsymbol{\epsilon}_3 $$ 은 서로 독립인 표준 가우시안입니다. **독립인 가우시안의 합은 다시 가우시안이고 분산은 더해지므로**, 세 노이즈를 합친 것의 분산만 계산하면 됩니다.

<br>

- $$ \alpha_3 \alpha_2(1 - \alpha_1) + \alpha_3(1 - \alpha_2) + (1 - \alpha_3) = 1 - \alpha_3 \alpha_2 \alpha_1 $$

<br>

- 이웃한 항끼리 모두 상쇄되고 처음과 끝만 남습니다. 노이즈 세 개를 따로 뽑는 대신 분산이 $$ 1 - \alpha_3 \alpha_2 \alpha_1 $$ 인 노이즈 하나를 뽑아도 분포가 같다는 뜻입니다. 일반적인 $$ t $$ 에 대해서는 $$ \bar{\alpha}_t := \prod_{s=1}^{t} \alpha_s $$ 로 두고 귀납법으로 보이겠습니다.
- $$ \mathbf{x}_{t-1} = \sqrt{\bar{\alpha}_{t-1}} \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_{t-1}} \bar{\boldsymbol{\epsilon}} $$ ($$ \bar{\boldsymbol{\epsilon}} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) $$) 가 성립한다고 가정하고 식 (6.1)에 대입합니다.

<br>

- $$ \mathbf{x}_t = \sqrt{\alpha_t} \sqrt{\bar{\alpha}_{t-1}} \mathbf{x}_0 + \underbrace{\sqrt{\alpha_t(1 - \bar{\alpha}_{t-1})} \, \bar{\boldsymbol{\epsilon}} + \sqrt{1 - \alpha_t} \, \boldsymbol{\epsilon}_t}_{\text{독립인 두 가우시안의 합}} $$

<br>

- 독립인 두 정규 분포의 합은 분산이 더해지는 정규 분포이므로 노이즈 부분의 분산은 $$ \alpha_t(1 - \bar{\alpha}_{t-1}) + 1 - \alpha_t = 1 - \bar{\alpha}_t $$ 입니다. 따라서 하나의 $$ \boldsymbol{\epsilon} $$ 으로 합쳐 쓸 수 있습니다.

<br>

- $$ q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N} \left( \mathbf{x}_t; \sqrt{\bar{\alpha}_t} \, \mathbf{x}_0, (1 - \bar{\alpha}_t) \mathbf{I} \right) \quad \Leftrightarrow \quad \mathbf{x}_t = \sqrt{\bar{\alpha}_t} \, \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \, \boldsymbol{\epsilon} \tag{6.2} $$

<br>

- $$ t = 1 $$ 일 때 $$ \bar{\alpha}_1 = \alpha_1 $$ 이므로 식 (6.1)과 같고, 귀납법이 완성됩니다. $$ \bar{\alpha}_T \to 0 $$ 이면 $$ \mathbf{x}_T \to \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 입니다.
- $$ \sqrt{\bar{\alpha}_t} $$ 는 신호의 계수, $$ \sqrt{1 - \bar{\alpha}_t} $$ 는 노이즈의 계수입니다. 두 계수의 제곱의 비 $$ \mathrm{SNR}(t) = \bar{\alpha}_t / (1 - \bar{\alpha}_t) $$ 가 각 time step의 **문제 난이도**를 결정합니다.

<br>

### **6.3. 실제 도로 영상에 노이즈 더하기**

<br>

- 12장의 예제 1에서 학습할 Cityscapes 전방 카메라 영상($$ 64 \times 128 $$) 한 장에 식 (6.2)를 그대로 적용해 보겠습니다. 영상은 $$ [-1, 1] $$ 로 정규화합니다. $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 와 값의 크기를 맞추기 위해서입니다.

<br>

```python
T = 1000
betas = np.linspace(1e-4, 0.02, T)          # beta_1, ..., beta_T  (index 0 <-> t = 1)
alphas = 1.0 - betas
alpha_bars = np.cumprod(alphas)

def q_sample(x0, t, eps):
    """x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps,  t in {1, ..., T}"""
    ab = alpha_bars[t - 1]
    return np.sqrt(ab) * x0 + np.sqrt(1.0 - ab) * eps

x0 = img.astype(np.float32) / 127.5 - 1.0   # img : (64, 128, 3) uint8
eps = np.random.randn(*x0.shape).astype(np.float32)
x_400 = q_sample(x0, 400, eps)              # x_0 -> x_400 를 한 번에
```

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex1/ex1_forward.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 윗줄이 위 코드의 linear schedule이고, 각 그림 위의 숫자는 신호의 계수 $$ \sqrt{\bar{\alpha}_t} $$ 입니다. 아랫줄의 cosine schedule은 8.5절에서 설명합니다.
- linear schedule에서는 $$ t = 400 $$ 에서 신호의 계수가 이미 0.44이고, $$ t \geq 600 $$ 은 눈으로는 노이즈와 구분되지 않습니다.
- 사라지는 순서도 볼 수 있습니다. 차선과 차의 윤곽 같은 **세부가 먼저 사라지고**, 도로, 건물, 하늘의 밝기 배치 같은 **큰 구도는 더 오래 남습니다.** 노이즈는 모든 주파수에 고르게 더해지지만, 자연 영상은 저주파 성분의 에너지가 크기 때문입니다. 따라서 reverse process는 반대로 큰 구도를 먼저 정하고 세부를 나중에 채우게 됩니다. 이 순서는 12.4절의 생성 과정 그림에서 다시 확인합니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/3.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 위 그래프는 linear schedule의 값들입니다. 왼쪽은 신호와 노이즈의 계수이고, 가운데의 SNR은 $$ t \approx 259 $$ 에서 1이 됩니다. $$ t = T $$ 에서는 $$ \bar{\alpha}_T \approx 4 \times 10^{-5} $$ 이므로 $$ \mathbf{x}_T $$ 에 원본이 거의 남지 않습니다. 오른쪽 $$ w_t $$ 는 8장에서 설명합니다.
- 식 (6.2)가 정말 식 (6.1)을 $$ t $$ 번 반복한 것과 같은 지 숫자로 확인해 보겠습니다. 픽셀 값 0.8에서 출발한 20만 개의 경로를 한 step씩 300번 진행한 결과와, 한 번에 점프한 결과의 평균과 표준편차를 비교합니다.

<br>

```python
N, t_check, x0_scalar = 200_000, 300, 0.8
x = np.full(N, x0_scalar)
for t in range(1, t_check + 1):             # 식 (6.1)을 300번 반복
    x = np.sqrt(alphas[t - 1]) * x + np.sqrt(betas[t - 1]) * np.random.randn(N)
x_jump = q_sample(x0_scalar, t_check, np.random.randn(N))   # 식 (6.2)로 한 번에
# step-by-step mean/std = 0.5063/0.7779
# closed-form  mean/std = 0.5048/0.7769
# theory       mean/std = 0.5037/0.7769
```

<br>

- 두 방법이 이론값 $$ \sqrt{\bar{\alpha}_{300}} \times 0.8 $$, $$ \sqrt{1 - \bar{\alpha}_{300}} $$ 과 샘플링 오차 범위 안에서 일치합니다.

<br>

## **7. DDPM의 ELBO 전개**

<br>

- 이제 reverse process $$ p_\theta $$ 를 학습할 loss를 유도합니다. 전략은 5장과 완전히 같습니다. **ELBO를 세우고, 계산 가능한 KL 항들로 쪼갭니다.**

<br>

### **7.1. 항등식 : VAE의 z를 x₁:T로 바꾸기**

<br>

- diffusion에서 관측은 원본 $$ \mathbf{x}_0 $$ 하나이고, 나머지 $$ \mathbf{x}_1, \ldots, \mathbf{x}_T $$ 는 관측되지 않은 latent입니다. 따라서 5.5절의 유도에서 $$ \mathbf{x} \to \mathbf{x}_0 $$, $$ \mathbf{z} \to \mathbf{x}_{1:T} $$ 로 바꾸기만 하면 모든 줄이 그대로 성립합니다. $$ q $$ 로는 6장의 forward process $$ q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) $$ 를 씁니다.

<br>

- $$ \begin{aligned} \log p_\theta(\mathbf{x}_0) & = \int q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \, \log \frac{p_\theta(\mathbf{x}_{0:T})}{p_\theta(\mathbf{x}_{1:T} \mid \mathbf{x}_0)} \, d\mathbf{x}_{1:T} \\ & = \int q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \, \log \left( \frac{p_\theta(\mathbf{x}_{0:T})}{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)} \cdot \frac{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)}{p_\theta(\mathbf{x}_{1:T} \mid \mathbf{x}_0)} \right) d\mathbf{x}_{1:T} \end{aligned} $$

<br>

- $$ \log p_\theta(\mathbf{x}_0) = \underbrace{\mathbb{E}_{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)} \left[ \log \frac{p_\theta(\mathbf{x}_{0:T})}{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)} \right]}_{\text{ELBO}} + D_{\mathrm{KL}} \left( q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \parallel p_\theta(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \right) \tag{7.1} $$

<br>

- VAE와 다른 점은 encoder에 해당하는 $$ q $$ 에 **학습할 파라미터가 없다**는 것입니다. 그래서 5.5절의 $$ \phi $$ 방향 최적화는 없고, ELBO를 $$ \theta $$ 에 대해서만 키웁니다.
- 5.5절에서 본 함정, 즉 "$$ q $$ 를 고정하고 $$ \theta $$ 로 ELBO만 키우면 좌변이 작아질 수도 있다" 는 위험을 여기서는 감수하는 셈입니다. $$ q $$ 를 바꿔 KL을 줄일 수 없기 때문입니다. 대신 $$ q $$ 를 좋게 **설계**합니다. 노이즈를 아주 조금씩 더하면 실제 역방향 분포가 가우시안에 가까워져서(9.3절), 가우시안으로 둔 $$ p_\theta $$ 가 그것을 따라갈 수 있고, 그만큼 KL도 작아질 수 있습니다.

<br>

### **7.2. Markov 가정**

<br>

- forward와 reverse 모두 바로 이전 상태에만 의존하는 Markov chain으로 둡니다. $$ T = 3 $$ 으로 먼저 써 보면 무엇을 생략하는지 보입니다. 확률의 곱셈 법칙만 쓰면 뒤로 갈수록 조건이 늘어나는데, Markov 성질로 바로 앞의 것만 남깁니다.

<br>

- $$ \begin{aligned} q(\mathbf{x}_1, \mathbf{x}_2, \mathbf{x}_3 \mid \mathbf{x}_0) & = q(\mathbf{x}_1 \mid \mathbf{x}_0) \, q(\mathbf{x}_2 \mid \mathbf{x}_1, \mathbf{x}_0) \, q(\mathbf{x}_3 \mid \mathbf{x}_2, \mathbf{x}_1, \mathbf{x}_0) \\ & = q(\mathbf{x}_1 \mid \mathbf{x}_0) \, q(\mathbf{x}_2 \mid \mathbf{x}_1) \, q(\mathbf{x}_3 \mid \mathbf{x}_2) \\ p_\theta(\mathbf{x}_{0:3}) & = p(\mathbf{x}_3) \, p_\theta(\mathbf{x}_2 \mid \mathbf{x}_3) \, p_\theta(\mathbf{x}_1 \mid \mathbf{x}_2) \, p_\theta(\mathbf{x}_0 \mid \mathbf{x}_1) \end{aligned} $$

<br>

- $$ q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) = \prod_{t=1}^{T} q(\mathbf{x}_t \mid \mathbf{x}_{t-1}), \qquad p_\theta(\mathbf{x}_{0:T}) = p(\mathbf{x}_T) \prod_{t=1}^{T} p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \tag{7.2} $$

<br>

- forward 쪽은 식 (6.1)로 **설계**했기 때문에 Markov가 됩니다. reverse 쪽은 **가정**입니다. 하지만 이 가정은 타당합니다. forward가 Markov이면 그 역방향도 Markov이기 때문입니다. 베이즈 정리로 $$ \mathbf{x}_{t-1} $$ 의 미래 $$ \mathbf{x}_{t:T} $$ 가 주어진 분포를 쓰면,

<br>

- $$ \begin{aligned} q(\mathbf{x}_{t-1} \mid \mathbf{x}_{t:T}) & = \frac{q(\mathbf{x}_{t-1}) \, q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) \prod_{s=t+1}^{T} q(\mathbf{x}_s \mid \mathbf{x}_{s-1})}{q(\mathbf{x}_t) \prod_{s=t+1}^{T} q(\mathbf{x}_s \mid \mathbf{x}_{s-1})} \\ & = \frac{q(\mathbf{x}_{t-1}) \, q(\mathbf{x}_t \mid \mathbf{x}_{t-1})}{q(\mathbf{x}_t)} = q(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \end{aligned} $$

<br>

- 가 되어 $$ \mathbf{x}_t $$ 보다 먼 미래는 모두 약분됩니다. $$ \mathbf{x}_t $$ 이후의 변화는 $$ \mathbf{x}_t $$ 만 통해서 $$ \mathbf{x}_{t-1} $$ 과 연결되기 때문입니다.

<br>

### **7.3. ELBO를 세 종류의 항으로 쪼개기**

<br>

- 이 글에서 가장 긴 전개입니다. 목표를 먼저 정해 두면 따라가기 쉽습니다. **모든 항을 "두 분포를 비교하는 KL" 모양으로 바꾸는 것**입니다. 가우시안끼리의 KL은 5.6절처럼 닫힌 형태로 계산되기 때문입니다. 네 단계로 나눠서 진행합니다.

<br>

#### **1단계 : 곱을 합으로**

<br>

- 식 (7.2)를 ELBO에 넣으면 로그 안의 곱이 합으로 바뀝니다. $$ t = 1 $$ 인 항은 역할이 달라서 따로 떼어 두겠습니다.

<br>

- $$ \begin{aligned} \text{ELBO} = \mathbb{E}_{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)} \Big[ & \log p(\mathbf{x}_T) + \log p_\theta(\mathbf{x}_0 \mid \mathbf{x}_1) - \log q(\mathbf{x}_1 \mid \mathbf{x}_0) \\ & + \sum_{t=2}^{T} \log p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) - \sum_{t=2}^{T} \log q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) \Big] \end{aligned} $$

<br>

- 이대로는 $$ p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) $$ 와 $$ q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) $$ 를 KL로 묶을 수 없습니다. KL은 **같은 확률 변수**에 대한 두 분포를 비교하는 것인데, 하나는 $$ \mathbf{x}_{t-1} $$ 의 분포이고 다른 하나는 $$ \mathbf{x}_t $$ 의 분포라서 방향이 반대입니다.

<br>

#### **2단계 : 필요 없는 변수 적분해 없애기**

<br>

- 기댓값은 $$ \mathbf{x}_1, \ldots, \mathbf{x}_T $$ 전체에 대한 것이지만, 합의 각 항에는 변수가 한두 개만 들어 있습니다. 나머지 변수는 적분하면 사라집니다. $$ p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) $$ 가 들어 있는 항을 보겠습니다. $$ \mathbf{x}_{t-1}, \mathbf{x}_t $$ 를 뺀 나머지 변수를 $$ \mathbf{x}_{\text{rest}} $$ 라고 쓰면,

<br>

- $$ \begin{aligned} \mathbb{E}_{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)} \left[ \log p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \right] & = \iint \log p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \underbrace{\left( \int q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \, d\mathbf{x}_{\text{rest}} \right)}_{= \, q(\mathbf{x}_{t-1}, \mathbf{x}_t \mid \mathbf{x}_0)} d\mathbf{x}_{t-1} \, d\mathbf{x}_t \\ & = \int \left( \int q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) \, \log p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \, d\mathbf{x}_{t-1} \right) q(\mathbf{x}_t \mid \mathbf{x}_0) \, d\mathbf{x}_t \end{aligned} $$

<br>

- 둘째 줄에서 결합 분포를 $$ q(\mathbf{x}_{t-1}, \mathbf{x}_t \mid \mathbf{x}_0) = q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) \, q(\mathbf{x}_t \mid \mathbf{x}_0) $$ 로 쪼갰습니다. 반대로 $$ q(\mathbf{x}_t \mid \mathbf{x}_{t-1}, \mathbf{x}_0) \, q(\mathbf{x}_{t-1} \mid \mathbf{x}_0) $$ 로도 쪼갤 수 있는데 굳이 이쪽을 고른 이유가 있습니다. **안쪽 적분을 $$ \mathbf{x}_{t-1} $$ 의 분포로 만들어야 $$ p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) $$ 와 짝이 맞아 KL이 되기 때문**입니다. 정답을 모르는 모델 $$ p_\theta $$ 와 비교할 상대로 "정답 $$ \mathbf{x}_0 $$ 를 알 때의 역방향 분포" 가 여기서 처음 등장합니다.

<br>

#### **3단계 : 방향을 뒤집는 베이즈 정리**

<br>

- 남은 $$ \log q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) $$ 도 $$ \mathbf{x}_{t-1} $$ 의 분포로 뒤집어야 합니다. 여기서 **가장 중요한 한 수**가 나옵니다. $$ t \geq 2 $$ 에 대해 Markov 성질로 $$ q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = q(\mathbf{x}_t \mid \mathbf{x}_{t-1}, \mathbf{x}_0) $$ 이고, 여기에 베이즈 정리를 적용합니다.

<br>

- $$ q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = q(\mathbf{x}_t \mid \mathbf{x}_{t-1}, \mathbf{x}_0) = \frac{q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) \, q(\mathbf{x}_t \mid \mathbf{x}_0)}{q(\mathbf{x}_{t-1} \mid \mathbf{x}_0)} \tag{7.3} $$

<br>

- 식 (7.3)은 두 가지 일을 동시에 합니다.
    - $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \cdot) $$ 가 되어 학습 대상 $$ p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) $$ 와 **확률 변수의 방향이 같아집니다.**
    - $$ \mathbf{x}_0 $$ 를 조건에 끼워 넣었기 때문에 $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) $$ 를 **닫힌 형태로 계산할 수 있습니다**(7.4절). $$ \mathbf{x}_0 $$ 없이 $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t) $$ 만으로는 계산할 수 없습니다.
- 식 (7.3)에 log를 씌워 $$ \log p_\theta $$ 와 묶으면 한 step의 항이 이렇게 나뉩니다.

<br>

- $$ \log p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) - \log q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \underbrace{\log \frac{p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t)}{q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)}}_{\text{(가) KL이 될 부분}} + \underbrace{\log q(\mathbf{x}_{t-1} \mid \mathbf{x}_0) - \log q(\mathbf{x}_t \mid \mathbf{x}_0)}_{\text{(나) 이웃끼리 상쇄될 부분}} $$

<br>

- **(가)** 에 2단계의 적분을 적용하면 안쪽 적분이 정확히 $$ -D_{\mathrm{KL}} \left( q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) \parallel p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \right) $$ 가 되고, 바깥에 $$ q(\mathbf{x}_t \mid \mathbf{x}_0) $$ 에 대한 기댓값이 남습니다.

<br>

#### **4단계 : 이웃한 항끼리 상쇄하기**

<br>

- **(나)** 의 기댓값을 $$ A_t := \mathbb{E}_{q(\mathbf{x}_t \mid \mathbf{x}_0)} \left[ \log q(\mathbf{x}_t \mid \mathbf{x}_0) \right] $$ 로 줄여 쓰겠습니다. 1단계에서 따로 떼어 둔 $$ -\log q(\mathbf{x}_1 \mid \mathbf{x}_0) $$ 의 기댓값은 $$ -A_1 $$ 입니다. 모두 더하면 다음과 같습니다.

<br>

- $$ -A_1 + \sum_{t=2}^{T} (A_{t-1} - A_t) = -A_1 + (A_1 - A_2) + (A_2 - A_3) + \cdots + (A_{T-1} - A_T) = -A_T $$

<br>

- 가운데가 모두 지워지고 맨 끝의 $$ -A_T $$ 만 남습니다. 이것을 1단계의 $$ \log p(\mathbf{x}_T) $$ 와 묶으면 마지막 KL이 만들어집니다.

<br>

- $$ \mathbb{E}_{q(\mathbf{x}_T \mid \mathbf{x}_0)} \left[ \log p(\mathbf{x}_T) - \log q(\mathbf{x}_T \mid \mathbf{x}_0) \right] = -D_{\mathrm{KL}} \left( q(\mathbf{x}_T \mid \mathbf{x}_0) \parallel p(\mathbf{x}_T) \right) $$

<br>

- 모두 모아 부호를 바꾸면 최종 loss $$ \mathcal{L} = - \text{ELBO} $$ 입니다.

<br>

- $$ \begin{aligned} \mathcal{L} & = \underbrace{-\mathbb{E}_{q(\mathbf{x}_1 \mid \mathbf{x}_0)} \left[ \log p_\theta(\mathbf{x}_0 \mid \mathbf{x}_1) \right]}_{L_0} + \underbrace{D_{\mathrm{KL}} \left( q(\mathbf{x}_T \mid \mathbf{x}_0) \parallel p(\mathbf{x}_T) \right)}_{L_T} \\ & \quad + \sum_{t=2}^{T} \underbrace{\mathbb{E}_{q(\mathbf{x}_t \mid \mathbf{x}_0)} \left[ D_{\mathrm{KL}} \left( q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) \parallel p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \right) \right]}_{L_{t-1}} \end{aligned} \tag{7.4} $$

<br>

- 세 종류의 항을 하나씩 보겠습니다.
    - $$ L_T $$ : $$ \theta $$ 가 없으므로 학습과 무관합니다. $$ \bar{\alpha}_T \approx 0 $$ 이면 거의 0입니다.
    - $$ L_0 $$ : VAE의 reconstruction error와 같은 모양입니다. $$ \mathbf{x}_1 \to \mathbf{x}_0 $$ 마지막 한 step만 담당하므로 $$ L_{t-1} $$ 들의 합에 비해 영향이 작습니다.
    - $$ L_{t-1} $$ : **"정답을 알 때의 한 step 역방향 분포"와 "모델의 한 step 역방향 분포"를 맞추는 항**입니다. 핵심은 이 항입니다.
- **$$ T = 1 $$ 로 두면 VAE가 됩니다.** 가운데 합이 통째로 사라지고 $$ L_0 + L_T $$ 만 남는데, $$ \mathbf{x}_1 $$ 을 $$ \mathbf{z} $$ 로 읽으면 식 (5.9)의 reconstruction error와 regularization과 같은 모양입니다(encoder를 학습하지 않는다는 점만 다릅니다). diffusion은 VAE의 latent를 여러 단계로 늘린 것이라고 볼 수 있습니다.

<br>

#### **숫자로 확인하기**

<br>

- 전개가 길었으니 정말 맞는지 확인해 보겠습니다. 픽셀이 하나뿐인 1차원에서 $$ T = 4 $$, $$ \beta = (0.1, 0.2, 0.3, 0.4) $$, $$ x_0 = 0.7 $$ 로 두고, 모델은 $$ p_\theta(x_{t-1} \mid x_t) = \mathcal{N}(a_t x_t + b_t, s_t^2) $$ 로 아무 숫자나 넣어 정했습니다. 학습한 모델이 아니어도 등식은 성립해야 합니다. 모든 분포가 가우시안이라 각 항을 정확히 계산할 수 있습니다.

<br>

| 항 | 값 |
| --- | --- |
| $$ L_T $$ | 0.1029 |
| $$ L_1, L_2, L_3 $$ ($$ t = 2, 3, 4 $$) | 0.4858, 0.1954, 0.1309 |
| $$ L_0 $$ | 0.2109 |
| ELBO = $$ -(L_T + \sum L_{t-1} + L_0) $$ | **-1.1260** |
| ELBO를 정의대로 표본 200만 개로 계산 | -1.1262 ± 0.0003 |
| 식 (7.1)의 KL | 0.0797 |
| ELBO + KL | **-1.0462** |
| $$ \log p_\theta(x_0) $$ 를 직접 계산 | **-1.0462** |

<br>

- 쪼갠 항들의 합이 정의대로 계산한 ELBO와 표본 오차 안에서 같고, 거기에 KL을 더하면 $$ \log p_\theta(x_0) $$ 와 정확히 일치합니다.

<br>

### **7.4. 정답을 아는 역방향 분포 q(xₜ₋₁ | xₜ, x₀)**

<br>

- 식 (7.3)을 $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) $$ 에 대해 다시 쓰면 우변이 모두 **이미 아는 분포**입니다.

<br>

- $$ \begin{aligned} q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) & = \frac{q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) \, q(\mathbf{x}_{t-1} \mid \mathbf{x}_0)}{q(\mathbf{x}_t \mid \mathbf{x}_0)} \\ & \propto \; \underbrace{\mathcal{N} \left( \mathbf{x}_t; \sqrt{\alpha_t} \, \mathbf{x}_{t-1}, \beta_t \mathbf{I} \right)}_{\text{식 (6.1)}} \; \underbrace{\mathcal{N} \left( \mathbf{x}_{t-1}; \sqrt{\bar{\alpha}_{t-1}} \, \mathbf{x}_0, (1 - \bar{\alpha}_{t-1}) \mathbf{I} \right)}_{\text{식 (6.2)}} \end{aligned} $$

<br>

- 분모는 $$ \mathbf{x}_{t-1} $$ 과 무관한 정규화 상수이므로 분자만 보면 됩니다. 분자는 **가우시안 두 개의 곱**이고, 지수가 모두 $$ \mathbf{x}_{t-1} $$ 의 2차식이므로 곱도 가우시안입니다. 그러면 지수를 $$ -\frac{(\mathbf{x}_{t-1} - \text{평균})^2}{2 \cdot \text{분산}} $$ 꼴로 정리하기만 하면 평균과 분산을 읽을 수 있습니다. 공분산이 모두 $$ \mathbf{I} $$ 의 상수배라서 픽셀끼리 섞이지 않으므로 벡터 그대로 전개해도 됩니다.
- 두 지수를 각각 펼치고 $$ \mathbf{x}_{t-1} $$ 이 들어 있는 항만 모읍니다.

<br>

- $$ \begin{aligned} -\frac{\lVert \mathbf{x}_t - \sqrt{\alpha_t} \mathbf{x}_{t-1} \rVert^2}{2 \beta_t} & = -\frac{\alpha_t}{2 \beta_t} \lVert \mathbf{x}_{t-1} \rVert^2 + \frac{\sqrt{\alpha_t}}{\beta_t} \mathbf{x}_t^{\top} \mathbf{x}_{t-1} + \text{const} \\ -\frac{\lVert \mathbf{x}_{t-1} - \sqrt{\bar{\alpha}_{t-1}} \mathbf{x}_0 \rVert^2}{2(1 - \bar{\alpha}_{t-1})} & = -\frac{1}{2(1 - \bar{\alpha}_{t-1})} \lVert \mathbf{x}_{t-1} \rVert^2 + \frac{\sqrt{\bar{\alpha}_{t-1}}}{1 - \bar{\alpha}_{t-1}} \mathbf{x}_0^{\top} \mathbf{x}_{t-1} + \text{const} \end{aligned} $$

<br>

- 더해서 2차항의 계수와 1차항의 계수를 각각 $$ A $$, $$ \mathbf{b} $$ 로 두고 제곱을 완성합니다.

<br>

- $$ \begin{aligned} & -\frac{1}{2} \underbrace{\left( \frac{\alpha_t}{\beta_t} + \frac{1}{1 - \bar{\alpha}_{t-1}} \right)}_{A} \lVert \mathbf{x}_{t-1} \rVert^2 + \underbrace{\left( \frac{\sqrt{\alpha_t}}{\beta_t} \mathbf{x}_t + \frac{\sqrt{\bar{\alpha}_{t-1}}}{1 - \bar{\alpha}_{t-1}} \mathbf{x}_0 \right)^{\top}}_{\mathbf{b}^{\top}} \mathbf{x}_{t-1} + \text{const} \\ & = -\frac{A}{2} \left\| \mathbf{x}_{t-1} - \frac{\mathbf{b}}{A} \right\|^2 + \text{const} \end{aligned} $$

<br>

- 따라서 분산은 $$ 1/A $$, 평균은 $$ \mathbf{b} / A $$ 입니다. 분산부터 통분합니다.

<br>

- $$ \tilde{\beta}_t = \frac{1}{A} = \left( \frac{\alpha_t(1 - \bar{\alpha}_{t-1}) + \beta_t}{\beta_t(1 - \bar{\alpha}_{t-1})} \right)^{-1} = \frac{\beta_t(1 - \bar{\alpha}_{t-1})}{\alpha_t - \alpha_t \bar{\alpha}_{t-1} + \beta_t} = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t} \beta_t $$

<br>

- 분모에서 $$ \alpha_t + \beta_t = 1 $$ 과 $$ \alpha_t \bar{\alpha}_{t-1} = \bar{\alpha}_t $$ 를 사용했습니다. 평균은 이 값에 $$ \mathbf{b} $$ 를 곱하면 됩니다.

<br>

- $$ \begin{aligned} \tilde{\boldsymbol{\mu}}_t = \frac{\mathbf{b}}{A} & = \frac{\beta_t(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t} \cdot \frac{\sqrt{\alpha_t}}{\beta_t} \mathbf{x}_t + \frac{\beta_t(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t} \cdot \frac{\sqrt{\bar{\alpha}_{t-1}}}{1 - \bar{\alpha}_{t-1}} \mathbf{x}_0 \\ & = \frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t} \mathbf{x}_t + \frac{\sqrt{\bar{\alpha}_{t-1}} \beta_t}{1 - \bar{\alpha}_t} \mathbf{x}_0 \end{aligned} $$

<br>

- 정리하면 다음과 같습니다.

<br>

- $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) = \mathcal{N} \left( \mathbf{x}_{t-1}; \tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0), \tilde{\beta}_t \mathbf{I} \right) \tag{7.5} $$

<br>

- $$ \tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t} \beta_t, \qquad \tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0) = \frac{\sqrt{\bar{\alpha}_{t-1}} \beta_t}{1 - \bar{\alpha}_t} \mathbf{x}_0 + \frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t} \mathbf{x}_t \tag{7.6} $$

<br>

- $$ \tilde{\boldsymbol{\mu}}_t $$ 는 $$ \mathbf{x}_0 $$ 와 $$ \mathbf{x}_t $$ 를 가중치를 두고 섞은 값입니다. linear schedule에서 두 계수를 계산해 보면 다음과 같습니다. 거의 다 걷어낸 $$ t = 2 $$ 에서는 정답 $$ \mathbf{x}_0 $$ 쪽으로 절반 넘게 끌려가지만, 노이즈가 많은 구간에서는 지금 위치 $$ \mathbf{x}_t $$ 에서 아주 조금만 움직입니다.

<br>

| $$ t $$ | 2 | 10 | 100 | 500 |
| --- | --- | --- | --- | --- |
| $$ \mathbf{x}_0 $$ 의 계수 | 0.545 | 0.147 | 0.019 | 0.003 |
| $$ \mathbf{x}_t $$ 의 계수 | 0.455 | 0.853 | 0.981 | 0.994 |

<br>

- 분산 $$ \tilde{\beta}_t $$ 는 항상 $$ \beta_t $$ 보다 작습니다. 노이즈를 더할 때의 불확실성 $$ \beta_t $$ 에서, 정답 $$ \mathbf{x}_0 $$ 를 알려 준 만큼 줄어든 것입니다.

<br>

## **8. ε-prediction과 최종 Loss**

<br>

### **8.1. 학습 대상을 무엇으로 둘 것인가**

<br>

- 이제 $$ p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) $$ 의 모양을 정하고 식 (7.5)에 맞춥니다. 세 가지를 결정합니다.
    - 모델에 $$ \mathbf{x}_t $$ 와 함께 **time step $$ t $$ 도 입력**합니다. 하나의 네트워크가 모든 노이즈 수준을 담당하기 때문입니다.
    - reverse process도 **가우시안으로 가정**합니다. $$ p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) = \mathcal{N}(\mathbf{x}_{t-1}; \boldsymbol{\mu}_\theta(\mathbf{x}_t, t), \sigma_t^2 \mathbf{I}) $$ 입니다. 이 가정이 왜 괜찮은 지는 9.3절에서 다룹니다.
    - 분산 $$ \sigma_t^2 $$ 은 학습하지 않고 미리 정합니다. 어떤 값으로 정할지는 KL을 계산한 뒤에 고르겠습니다.

<br>

- 분산이 각각 $$ \tilde{\beta}_t $$, $$ \sigma_t^2 $$ 인 두 가우시안의 KL을 픽셀 하나에 대해 계산합니다. 이 절에서만 픽셀 첨자를 생략하고 $$ x := x_{t-1} $$ 로 쓰겠습니다. 5.6절의 계산에서 $$ \mathcal{N}(0, 1) $$ 자리에 $$ \mathcal{N}(\mu_\theta, \sigma_t^2) $$ 를 넣은 것입니다.

<br>

- $$ \begin{aligned} D_{\mathrm{KL}} & = \mathbb{E}_{x \sim \mathcal{N}(\tilde{\mu}_t, \tilde{\beta}_t)} \left[ -\frac{1}{2} \log (2 \pi \tilde{\beta}_t) - \frac{(x - \tilde{\mu}_t)^2}{2 \tilde{\beta}_t} + \frac{1}{2} \log (2 \pi \sigma_t^2) + \frac{(x - \mu_\theta)^2}{2 \sigma_t^2} \right] \\ & = \frac{1}{2} \log \frac{\sigma_t^2}{\tilde{\beta}_t} - \frac{\mathbb{E}[(x - \tilde{\mu}_t)^2]}{2 \tilde{\beta}_t} + \frac{\mathbb{E}[(x - \mu_\theta)^2]}{2 \sigma_t^2} \end{aligned} $$

<br>

- 두 기댓값을 구합니다. 앞의 것은 분산의 정의 그대로 $$ \tilde{\beta}_t $$ 입니다. 뒤의 것은 중심이 $$ \tilde{\mu}_t $$ 가 아니라 $$ \mu_\theta $$ 이므로 $$ x - \mu_\theta = (x - \tilde{\mu}_t) + (\tilde{\mu}_t - \mu_\theta) $$ 로 나눠서 제곱합니다. 교차항은 $$ \mathbb{E}[x - \tilde{\mu}_t] = 0 $$ 이라 사라집니다.

<br>

- $$ \mathbb{E}[(x - \mu_\theta)^2] = \mathbb{E}[(x - \tilde{\mu}_t)^2] + 2 (\tilde{\mu}_t - \mu_\theta) \, \mathbb{E}[x - \tilde{\mu}_t] + (\tilde{\mu}_t - \mu_\theta)^2 = \tilde{\beta}_t + (\tilde{\mu}_t - \mu_\theta)^2 $$

<br>

- 대입하고 픽셀 $$ i $$ 에 대해 모두 더하면 다음과 같습니다.

<br>

- $$ D_{\mathrm{KL}} = \frac{1}{2} \sum_{i=1}^{D} \left( \log \frac{\sigma_t^2}{\tilde{\beta}_t} + \frac{\tilde{\beta}_t + (\tilde{\mu}_{t, i} - \mu_{\theta, i})^2}{\sigma_t^2} - 1 \right) $$

<br>

- $$ q $$ 와 $$ p_\theta $$ 를 비슷하게 만들고 싶으므로 분산부터 맞춰 $$ \sigma_t^2 = \tilde{\beta}_t $$ 로 둡니다. $$ \tilde{\beta}_t $$ 는 schedule만으로 정해지는 숫자라 테스트 때도 쓸 수 있습니다. 그러면 괄호 안이 $$ \log 1 + 1 + (\tilde{\mu}_{t, i} - \mu_{\theta, i})^2 / \tilde{\beta}_t - 1 $$ 이 되어 로그 항과 상수가 모두 상쇄되고 **평균 차이의 제곱만** 남습니다.

<br>

- $$ L_{t-1} = \mathbb{E}_q \left[ \frac{1}{2 \sigma_t^2} \lVert \tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0) - \boldsymbol{\mu}_\theta(\mathbf{x}_t, t) \rVert^2 \right] + \text{const} \tag{8.1} $$

<br>

- $$ \boldsymbol{\mu}_\theta $$ 도 분산처럼 $$ \tilde{\boldsymbol{\mu}}_t $$ 로 두면 끝날 것 같지만 그럴 수 없습니다. 식 (7.6)의 $$ \tilde{\boldsymbol{\mu}}_t $$ 에는 테스트 때 알 수 없는 $$ \mathbf{x}_0 $$ 가 들어 있기 때문입니다. **그래서 학습이 필요한 것은 평균뿐**입니다. 그렇다고 네트워크가 $$ \tilde{\boldsymbol{\mu}}_t $$ 를 직접 맞히게 하면, 7.4절의 표에서 본 것처럼 $$ t $$ 에 따라 $$ \tilde{\boldsymbol{\mu}}_t $$ 의 성격이 $$ \mathbf{x}_0 $$ 에 가까운 값에서 $$ \mathbf{x}_t $$ 에 가까운 값으로 크게 바뀝니다. 대부분의 $$ t $$ 에서 정답이 입력 $$ \mathbf{x}_t $$ 와 거의 같아서, 네트워크가 배워야 할 진짜 정보가 작은 차이 속에 묻힙니다.

<br>

### **8.2. μ̃ₜ를 노이즈로 다시 쓰기**

<br>

- 식 (6.2)를 뒤집으면 $$ \mathbf{x}_0 = (\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon}) / \sqrt{\bar{\alpha}_t} $$ 입니다. 이것을 식 (7.6)에 대입하고 $$ \mathbf{x}_t $$ 의 계수를 정리하면,

<br>

- $$ \begin{aligned} \tilde{\boldsymbol{\mu}}_t & = \frac{\sqrt{\bar{\alpha}_{t-1}} \beta_t}{(1 - \bar{\alpha}_t) \sqrt{\bar{\alpha}_t}} \left( \mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon} \right) + \frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t} \mathbf{x}_t \\ & = \left( \frac{\beta_t}{\sqrt{\alpha_t}(1 - \bar{\alpha}_t)} + \frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t} \right) \mathbf{x}_t - \frac{\beta_t \sqrt{1 - \bar{\alpha}_t}}{\sqrt{\alpha_t}(1 - \bar{\alpha}_t)} \boldsymbol{\epsilon} \\ & = \frac{\beta_t + \alpha_t(1 - \bar{\alpha}_{t-1})}{\sqrt{\alpha_t}(1 - \bar{\alpha}_t)} \mathbf{x}_t - \frac{\beta_t}{\sqrt{\alpha_t} \sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon} \\ & = \frac{1}{\sqrt{\alpha_t}} \left( \mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon} \right) \end{aligned} \tag{8.2} $$

<br>

- 두 번째 줄에서 $$ \sqrt{\bar{\alpha}_{t-1}} / \sqrt{\bar{\alpha}_t} = 1 / \sqrt{\alpha_t} $$ 를, 마지막 줄에서 다시 $$ \beta_t + \alpha_t(1 - \bar{\alpha}_{t-1}) = 1 - \bar{\alpha}_t $$ 를 사용했습니다. 복잡하던 $$ \mathbf{x}_t $$ 의 계수가 $$ 1 / \sqrt{\alpha_t} $$ 하나로 정리됩니다.
- 식 (8.2)에서 $$ \mathbf{x}_t $$ 는 모델의 입력이므로 이미 알고 있습니다. **모르는 것은 $$ \boldsymbol{\epsilon} $$ 하나뿐**입니다. 그래서 $$ \boldsymbol{\mu}_\theta $$ 를 같은 모양으로 두고 노이즈만 네트워크가 예측하게 합니다.

<br>

- $$ \boldsymbol{\mu}_\theta(\mathbf{x}_t, t) = \frac{1}{\sqrt{\alpha_t}} \left( \mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \right) \tag{8.3} $$

<br>

- 식 (8.2), (8.3)을 식 (8.1)에 대입하면 $$ \mathbf{x}_t $$ 는 상쇄되고 노이즈 차이만 남습니다.

<br>

- $$ \begin{aligned} \frac{1}{2 \sigma_t^2} \lVert \tilde{\boldsymbol{\mu}}_t - \boldsymbol{\mu}_\theta \rVert^2 & = \frac{1}{2 \sigma_t^2} \left\| \frac{1}{\sqrt{\alpha_t}} \left( \mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon} \right) - \frac{1}{\sqrt{\alpha_t}} \left( \mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon}_\theta \right) \right\|^2 \\ & = \frac{1}{2 \sigma_t^2} \left\| \frac{\beta_t}{\sqrt{\alpha_t} \sqrt{1 - \bar{\alpha}_t}} (\boldsymbol{\epsilon}_\theta - \boldsymbol{\epsilon}) \right\|^2 = \frac{\beta_t^2}{2 \sigma_t^2 \alpha_t(1 - \bar{\alpha}_t)} \lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta \rVert^2 \end{aligned} $$

<br>

- $$ \begin{aligned} L_{t-1} & = \mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}} \left[ w_t \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta \left( \sqrt{\bar{\alpha}_t} \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon}, \, t \right) \right\|^2 \right] \\ w_t & = \frac{\beta_t^2}{2 \sigma_t^2 \alpha_t(1 - \bar{\alpha}_t)} \end{aligned} \tag{8.4} $$

<br>

- 네트워크가 **이미지에 섞인 노이즈를 맞히는** 회귀 문제가 되었습니다. 이를 `ε-prediction` 이라고 합니다. 3장의 관점으로 보면 $$ p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) $$ 를 가우시안으로 가정했기 때문에 MSE가 나온 것입니다. 기댓값이 $$ \mathbf{x}_t $$ 에서 $$ \boldsymbol{\epsilon} $$ 으로 바뀐 것은 식 (6.2)가 reparameterization이기 때문입니다. $$ q(\mathbf{x}_t \mid \mathbf{x}_0) $$ 에서 $$ \mathbf{x}_t $$ 를 뽑는 것과 $$ \boldsymbol{\epsilon} $$ 을 뽑아 식 (6.2)에 넣는 것은 같은 일입니다.

<br>

### **8.3. Monte Carlo로 t를 샘플링하고 가중치 버리기**

<br>

- 식 (7.4)의 $$ \sum_{t=2}^{T} $$ 를 매 iteration마다 모두 계산하려면 이미지 한 장에 네트워크를 999번 통과시켜야 합니다. 여기에도 Monte Carlo를 씁니다. $$ t $$ 를 $$ \{2, \ldots, T\} $$ 에서 고르게 뽑으면 각 $$ t $$ 의 확률이 $$ 1 / (T - 1) $$ 이므로,

<br>

- $$ \begin{aligned} \mathbb{E}_{t} \left[ f(t) \right] & = \sum_{t=2}^{T} f(t) \cdot \frac{1}{T - 1} \\ \Rightarrow \quad \sum_{t=2}^{T} f(t) & = (T - 1) \, \mathbb{E}_t \left[ f(t) \right] \approx (T - 1) \, f(t^{(1)}), \qquad t^{(1)} \sim \mathrm{Uniform} \{2, \ldots, T\} \end{aligned} $$

<br>

- $$ t $$ 를 한 개만 뽑아도 치우침 없이 근사할 수 있습니다. $$ \mathbf{x}_0 $$ 와 $$ \boldsymbol{\epsilon} $$ 도 마찬가지로 한 개씩 뽑습니다. 앞의 $$ (T - 1) $$ 은 상수이므로 학습률에 흡수시켜 버립니다.
- 남은 것은 가중치 $$ w_t $$ 입니다. $$ \sigma_t^2 = \tilde{\beta}_t $$ 를 대입하면 $$ w_t = \beta_t / (2 \alpha_t(1 - \bar{\alpha}_{t-1})) $$ 로 정리되며, 6.3절 그래프의 오른쪽이 이 값입니다. $$ w_2 \approx 0.60 $$, $$ w_T \approx 0.010 $$ 으로 **작은 $$ t $$ 에서 약 60배** 큽니다. 그대로 쓰면 노이즈가 거의 없는 쉬운 step에 학습이 몰립니다.
- DDPM은 $$ w_t $$ 를 버리고 모든 $$ t $$ 를 같은 가중치로 학습했을 때 샘플 품질이 더 좋다고 보고합니다. 엄밀히는 더 이상 ELBO가 아니라 **가중치를 바꾼 ELBO**를 키우는 것이고, likelihood보다 생성 품질을 택한 것입니다.
- $$ t = 1 $$ 을 담당하는 $$ L_0 $$ 도 같은 모양이 됩니다. $$ L_0 = -\log p_\theta(\mathbf{x}_0 \mid \mathbf{x}_1) $$ 에서 decoder를 가우시안으로 두면 5.6절처럼 $$ \lVert \mathbf{x}_0 - \boldsymbol{\mu}_\theta(\mathbf{x}_1, 1) \rVert^2 $$ 에 비례합니다. 식 (6.2)를 $$ t = 1 $$ 에서 뒤집은 $$ \mathbf{x}_0 = (\mathbf{x}_1 - \sqrt{1 - \alpha_1} \, \boldsymbol{\epsilon}) / \sqrt{\alpha_1} $$ 과, 식 (8.3)에 $$ t = 1 $$ 을 넣은 $$ \boldsymbol{\mu}_\theta = (\mathbf{x}_1 - \sqrt{1 - \alpha_1} \, \boldsymbol{\epsilon}_\theta) / \sqrt{\alpha_1} $$ 을 빼면,

<br>

- $$ \lVert \mathbf{x}_0 - \boldsymbol{\mu}_\theta(\mathbf{x}_1, 1) \rVert^2 = \frac{1 - \alpha_1}{\alpha_1} \lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_1, 1) \rVert^2 $$

<br>

- 이 되어 역시 노이즈를 맞히는 문제입니다. 그래서 $$ t $$ 의 범위를 $$ \{1, \ldots, T\} $$ 로 넓혀 하나의 식으로 씁니다. 이렇게 얻은 최종 loss가 `L_simple` 입니다.

<br>

- $$ L_{\text{simple}} = \mathbb{E}_{t \sim \mathrm{U} \{1, \ldots, T\}, \; \mathbf{x}_0 \sim p_{\text{data}}, \; \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})} \left[ \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta \left( \sqrt{\bar{\alpha}_t} \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon}, \, t \right) \right\|^2 \right] \tag{8.5} $$

<br>

- 긴 유도를 거쳤지만 학습 코드는 6줄입니다.

<br>

```python
for x0 in loader:
    t = torch.randint(1, T + 1, (x0.shape[0],))             # 1. t ~ U{1, ..., T}
    eps = torch.randn_like(x0)                              # 2. eps ~ N(0, I)
    ab = alpha_bars[t - 1].view(-1, *[1] * (x0.dim() - 1))
    xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps             # 3. 식 (6.2)로 한 번에 x_t 생성
    loss = ((eps - model(xt, t)) ** 2).mean()               # 4. 식 (8.5)
    opt.zero_grad(); loss.backward(); opt.step()
```

<br>

### **8.4. 노이즈를 맞히는 것 = x₀를 맞히는 것**

<br>

- 식 (6.2)를 이용하면 $$ \boldsymbol{\epsilon}_\theta $$ 로부터 언제든 $$ \mathbf{x}_0 $$ 추정치를 만들 수 있습니다.

<br>

- $$ \hat{\mathbf{x}}_0(\mathbf{x}_t, t) = \frac{\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t} \, \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)}{\sqrt{\bar{\alpha}_t}} \tag{8.6} $$

<br>

- 그리고 식 (8.3)의 $$ \boldsymbol{\mu}_\theta $$ 는 식 (7.6)의 $$ \tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0) $$ 에 $$ \mathbf{x}_0 $$ 대신 $$ \hat{\mathbf{x}}_0 $$ 를 넣은 것과 정확히 같습니다. 즉 DDPM의 한 step은 다음과 같이 읽을 수 있습니다.
    - **(1) 지금의 $$ \mathbf{x}_t $$ 를 보고 원본 $$ \hat{\mathbf{x}}_0 $$ 를 추정한다.**
    - **(2) "원본이 $$ \hat{\mathbf{x}}_0 $$ 였다면" 의 역방향 분포 $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \hat{\mathbf{x}}_0) $$ 에서 한 step 샘플링한다.**
- 이 해석이 10장의 DDIM을 이해하는 열쇠입니다. 또한 네트워크가 $$ \boldsymbol{\epsilon} $$ 대신 $$ \mathbf{x}_0 $$ 나 둘의 조합 $$ \mathbf{v} = \sqrt{\bar{\alpha}_t}\boldsymbol{\epsilon} - \sqrt{1 - \bar{\alpha}_t}\mathbf{x}_0 $$ 를 예측하게 해도 수학적으로는 서로 변환 가능한 같은 모델이며(`x₀-prediction`, `v-prediction`), 차이는 $$ t $$ 별 학습 난이도의 균형, 즉 학습 안정성에 있습니다. 이 차이는 8.5절에서 식으로 확인합니다.

<br>

### **8.5. noise schedule과 예측 대상 : cosine schedule, v-prediction**

<br>

- 지금까지 유도한 DDPM은 두 가지를 정해 두고 출발했습니다. 노이즈를 섞는 속도는 **linear schedule**, 네트워크가 맞히는 대상은 **노이즈 $$ \boldsymbol{\epsilon} $$** 입니다. 둘 다 바꿀 수 있는 선택이며, 이 글의 예제들은 이 두 선택을 함께 바꾼 설정을 비교합니다. 두 선택은 서로 독립인 축입니다.

<br>

| 축 | 정하는 것 | 이 글에서 쓰는 선택지 |
| --- | --- | --- |
| noise schedule | $$ t $$ 에 따라 $$ \bar{\alpha}_t $$ 가 줄어드는 모양 | linear, cosine |
| 예측 대상 (parameterization) | 네트워크 출력이 무엇인가 | $$ \boldsymbol{\epsilon} $$, $$ \mathbf{v} $$ |

<br>

- 논문 설명 영상 : Improved Denoising Diffusion Probabilistic Models

<br>
<center><iframe src="https://www.youtube.com/embed/VhgztpfAZbQ" title="Improved Denoising Diffusion Probabilistic Models" width="800" height="450" style="border:0; max-width:100%;" allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen loading="lazy"></iframe></center>
<br>

- **cosine schedule** 은 $$ \beta_t $$ 대신 $$ \bar{\alpha}_t $$ 를 직접 정의합니다.

<br>

- $$ \bar{\alpha}_t = \frac{f(t)}{f(0)}, \qquad f(t) = \cos^2\left( \frac{t/T + s}{1 + s} \cdot \frac{\pi}{2} \right), \qquad s = 0.008 \tag{8.7} $$

<br>

- $$ \beta_t = 1 - \bar{\alpha}_t / \bar{\alpha}_{t-1} $$ 로 되돌려 계산하고, $$ t $$ 가 $$ T $$ 에 가까울 때 $$ \beta_t $$ 가 1에 너무 가까워지지 않도록 0.999에서 자릅니다.
- 6.3절의 그림과 두 schedule의 SNR을 비교하면 차이가 분명합니다.

<br>

|  | linear | cosine |
| --- | --- | --- |
| $$ \mathrm{SNR}(t) = 1 $$ 이 되는 $$ t $$ | 약 259 | 약 496 |
| $$ \mathrm{SNR}(t) < 10^{-2} $$ 인 구간 | $$ t \geq 675 $$ (전체의 약 1/3) | $$ t \geq 937 $$ (약 6%) |
| $$ \bar{\alpha}_T $$ | $$ 4.0 \times 10^{-5} $$ | $$ 2.4 \times 10^{-9} $$ |

<br>

- linear schedule은 정보를 너무 빨리 지웁니다. 1000개의 time step 중 약 1/3이 사실상 노이즈만 있는 구간이라 학습과 샘플링에서 그만큼이 낭비됩니다. cosine은 SNR을 log 스케일에서 더 고르게 줄여서 모든 구간이 의미 있는 난이도를 갖게 합니다.
- 끝점의 차이도 있습니다. 생성은 순수한 $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 에서 시작하는데, linear는 학습 때의 $$ \mathbf{x}_T $$ 에 원본이 미세하게 남아 있어서 학습 때 본 마지막 상태와 생성을 시작하는 상태가 조금 다릅니다. cosine은 이 차이가 훨씬 작습니다.

<br>

- 논문 설명 영상 : Progressive Distillation for Fast Sampling of Diffusion Models

<br>
<center><iframe src="https://www.youtube.com/embed/9BFz9GzcEiM" title="Progressive Distillation for Fast Sampling of Diffusion Models" width="800" height="450" style="border:0; max-width:100%;" allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen loading="lazy"></iframe></center>
<br>

- **v-prediction** 은 노이즈와 원본을 섞은 값을 예측합니다. 표기를 줄이기 위해 $$ a_t = \sqrt{\bar{\alpha}_t} $$, $$ b_t = \sqrt{1 - \bar{\alpha}_t} $$ ($$ a_t^2 + b_t^2 = 1 $$) 로 두겠습니다.

<br>

- $$ \mathbf{x}_t = a_t \mathbf{x}_0 + b_t \boldsymbol{\epsilon}, \qquad \mathbf{v} := a_t \boldsymbol{\epsilon} - b_t \mathbf{x}_0 \tag{8.8} $$

<br>

- $$ \mathbf{x}_t $$ 와 $$ \mathbf{v} $$ 를 알면 $$ \mathbf{x}_0 $$ 와 $$ \boldsymbol{\epsilon} $$ 을 모두 되돌릴 수 있습니다. $$ a_t \mathbf{x}_t - b_t \mathbf{v} = (a_t^2 + b_t^2)\mathbf{x}_0 + (a_t b_t - a_t b_t)\boldsymbol{\epsilon} = \mathbf{x}_0 $$ 이고, 같은 방법으로 $$ \boldsymbol{\epsilon} $$ 도 구합니다.

<br>

- $$ \hat{\mathbf{x}}_0 = a_t \mathbf{x}_t - b_t \hat{\mathbf{v}}, \qquad \hat{\boldsymbol{\epsilon}} = b_t \mathbf{x}_t + a_t \hat{\mathbf{v}} \tag{8.9} $$

<br>

- 따라서 v를 예측하는 모델도 식 (8.9)로 $$ \hat{\boldsymbol{\epsilon}} $$ 을 만들면 9장의 DDPM 샘플러와 10장의 DDIM 샘플러를 그대로 쓸 수 있습니다.
- 그렇다면 무엇이 달라질까요? 같은 $$ \mathbf{x}_t $$ 에서 식 (8.9)를 쓰면 $$ \boldsymbol{\epsilon} - \hat{\boldsymbol{\epsilon}} = a_t (\mathbf{v} - \hat{\mathbf{v}}) $$, $$ \mathbf{x}_0 - \hat{\mathbf{x}}_0 = -b_t (\mathbf{v} - \hat{\mathbf{v}}) $$ 이므로, v의 loss를 다른 두 loss로 옮겨 쓸 수 있습니다.

<br>

- $$ \begin{aligned} \lVert \mathbf{v} - \hat{\mathbf{v}} \rVert^2 & = \frac{1}{\bar{\alpha}_t} \lVert \boldsymbol{\epsilon} - \hat{\boldsymbol{\epsilon}} \rVert^2 = \left( 1 + \frac{1}{\mathrm{SNR}(t)} \right) \lVert \boldsymbol{\epsilon} - \hat{\boldsymbol{\epsilon}} \rVert^2 \\ & = \left( 1 + \mathrm{SNR}(t) \right) \lVert \mathbf{x}_0 - \hat{\mathbf{x}}_0 \rVert^2 \end{aligned} \tag{8.10} $$

<br>

- 즉 세 방식은 같은 모델을 다르게 표현한 것이고, **차이는 $$ t $$ 별 가중치**뿐입니다. 8.3절의 `L_simple` 은 모든 $$ t $$ 의 $$ \boldsymbol{\epsilon} $$ 오차를 같은 무게로 봅니다. v-prediction은 여기에 $$ 1 + 1/\mathrm{SNR}(t) $$ 를 곱한 것과 같아서, 노이즈가 많은 구간의 오차를 더 무겁게 봅니다.
- 이 가중치가 왜 도움이 되는 지는 $$ \hat{\mathbf{x}}_0 $$ 를 계산하는 식 (8.6)을 보면 보입니다. $$ \hat{\mathbf{x}}_0 = (\mathbf{x}_t - b_t \hat{\boldsymbol{\epsilon}}) / a_t $$ 에서 노이즈가 많은 구간은 $$ a_t \to 0 $$ 이라서, $$ \boldsymbol{\epsilon} $$ 의 작은 오차가 $$ 1/a_t $$ 배로 커져 $$ \hat{\mathbf{x}}_0 $$ 에 들어갑니다. `L_simple` 은 이 구간의 오차를 가볍게 보기 때문에 $$ \hat{\mathbf{x}}_0 $$ 가 크게 틀려도 loss는 작습니다. 10장의 DDIM처럼 step을 크게 건너뛰는 샘플러는 매 step $$ \hat{\mathbf{x}}_0 $$ 에 크게 의존하므로 이 오차가 결과에 그대로 드러납니다. v는 모든 $$ t $$ 에서 정답의 크기가 비슷하고(데이터의 분산이 1 근처라면 $$ \mathrm{Var}(\mathbf{v}) \approx a_t^2 + b_t^2 = 1 $$), 노이즈가 많은 구간의 $$ \hat{\mathbf{x}}_0 $$ 오차를 직접 줄이도록 학습됩니다.

<br>

- 코드에서는 학습 타깃과 변환 두 줄만 바뀝니다.

<br>

```python
a, b = alpha_bars[t - 1].sqrt().view(-1, 1, 1, 1), (1 - alpha_bars[t - 1]).sqrt().view(-1, 1, 1, 1)
xt = a * x0 + b * eps
loss = ((a * eps - b * x0 - model(xt, t)) ** 2).mean()     # 식 (8.8)의 v 를 타깃으로

v_hat = model(xt, t)                                        # 샘플링 : 식 (8.9)로 되돌린 뒤 기존 샘플러 사용
x0_hat, eps_hat = a * xt - b * v_hat, b * xt + a * v_hat
```

<br>

- 이 글의 예제 1, 2는 **v + cosine** (`v_cos`) 과 **ε + linear** (`eps_lin`) 을 비교합니다. 두 축이 동시에 바뀌므로, 결과의 차이를 "v 덕분" 이나 "cosine 덕분" 하나로 나눌 수는 없습니다. 이 점은 결과를 해석할 때 계속 염두에 두겠습니다.

<br>

## **9. DDPM의 샘플링과 가우시안 가정**

<br>

### **9.1. 샘플링 알고리즘**

<br>

- 학습이 끝나면 $$ p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) = \mathcal{N}(\boldsymbol{\mu}_\theta(\mathbf{x}_t, t), \sigma_t^2 \mathbf{I}) $$ 를 알게 되므로, 여기에서 차례로 뽑기만 하면 이미지가 만들어집니다.
    - $$ \mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 를 뽑습니다.
    - $$ \mathbf{x}_t $$ 를 네트워크에 넣어 섞여 있는 노이즈 $$ \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) $$ 를 예측합니다.
    - 식 (8.3)으로 평균을 계산하고, 표준편차 $$ \sigma_t = \sqrt{\tilde{\beta}_t} $$ 인 새 노이즈를 더해 $$ \mathbf{x}_{t-1} $$ 을 얻습니다. 5.7절의 reparameterization 그대로입니다.
    - $$ t = T, T-1, \ldots, 1 $$ 에 대해 반복합니다.

<br>

- $$ \begin{aligned} \mathbf{x}_{t-1} & = \frac{1}{\sqrt{\alpha_t}} \left( \mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \right) + \sigma_t \mathbf{z} \\ \mathbf{z} & \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \text{ if } t > 1, \; \; \mathbf{z} = \mathbf{0} \text{ if } t = 1 \end{aligned} \tag{9.1} $$

<br>

- $$ t = 1 $$ 에서 노이즈를 더하지 않는 이유는 $$ \tilde{\beta}_1 = 0 $$ 이기 때문입니다($$ \bar{\alpha}_0 = 1 $$). 정답을 알 때 $$ q(\mathbf{x}_0 \mid \mathbf{x}_1, \mathbf{x}_0) $$ 는 $$ \mathbf{x}_0 $$ 위의 delta 함수이므로 평균인 $$ \hat{\mathbf{x}}_0 $$ 를 그대로 출력합니다.

<br>

```python
@torch.no_grad()
def ddpm_sample(model, xT, zs=None):
    """xT ~ N(0, I) 에서 시작. zs 는 각 t의 노이즈 z 를 직접 지정하고 싶을 때만 사용"""
    x = xT
    for t in range(T, 0, -1):
        eps = model(x, torch.full((x.shape[0],), t))
        mu = (x - betas[t-1] / (1 - alpha_bars[t-1]).sqrt() * eps) / alphas[t-1].sqrt()   # 식 (8.3)
        z = torch.randn_like(x) if zs is None else zs[t]
        x = mu + beta_tildes[t-1].sqrt() * z if t > 1 else mu                              # 식 (9.1)
    return x
```

<br>

### **9.2. 노이즈 항의 역할 : 평균만 따라가면 생기는 일**

<br>

- 식 (9.1)에서 $$ \sigma_t \mathbf{z} $$ 를 빼고 $$ \boldsymbol{\mu}_\theta $$ 만 따라가면 어떻게 될까요? 결정론적이라 더 깔끔한 결과가 나올 것 같지만, 11장의 2D 점 실험에서 실제로 해 보면 **모든 샘플이 한 점으로 모여 버립니다**(11장 그림의 `DDPM, mean only`, 샘플들의 표준편차 0.004).
- 이유는 식 (9.1)의 평균을 10장의 식으로 다시 쓰면 보입니다. $$ \boldsymbol{\mu}_\theta = \sqrt{\bar{\alpha}_{t-1}} \hat{\mathbf{x}}_0 + \sqrt{1 - \bar{\alpha}_{t-1} - \tilde{\beta}_t} \, \boldsymbol{\epsilon}_\theta $$ 입니다. $$ \mathbf{x}_{t-1} $$ 이 가져야 할 노이즈 분산은 $$ 1 - \bar{\alpha}_{t-1} $$ 인데 평균에는 $$ 1 - \bar{\alpha}_{t-1} - \tilde{\beta}_t $$ 만큼만 들어 있고, 부족한 $$ \tilde{\beta}_t $$ 는 $$ \sigma_t \mathbf{z} $$ 가 채우도록 설계되어 있습니다. 이것을 빼면 매 step마다 노이즈가 $$ \tilde{\beta}_t $$ 만큼씩 덜 남습니다. 그런데 모델은 다음 step에서도 입력에 노이즈가 $$ 1 - \bar{\alpha}_{t-1} $$ 만큼 있다고 가정하고 걷어내므로, 실제로는 없는 노이즈 대신 신호를 깎아 내게 됩니다. 이것이 1000번 누적되면 샘플들의 차이가 모두 깎여 나가 데이터의 평균 근처 한 점으로 모입니다.
- 결정론적으로 샘플링하고 싶다면 평균만 쓰는 것이 아니라 **분산 $$ 1 - \bar{\alpha}_{t-1} $$ 을 모두 $$ \boldsymbol{\epsilon}_\theta $$ 로 채우는** 방식이어야 하며, 이것이 10장의 DDIM($$ \eta = 0 $$) 입니다.

<br>

### **9.3. 한 step을 가우시안으로 근사할 수 있는 조건**

<br>

- 8.1절에서 $$ p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) $$ 를 가우시안으로 두면서 미뤄 둔 질문입니다. 학습 타깃 $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) $$ 는 7.4절에서 보인 대로 정확히 가우시안입니다. 하지만 모델이 실제로 흉내내야 하는 것은 $$ \mathbf{x}_0 $$ 를 모르는 $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t) $$ 입니다.

<br>

- $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t) = \int q(\mathbf{x}_{t-1}, \mathbf{x}_0 \mid \mathbf{x}_t) \, d\mathbf{x}_0 = \int \underbrace{q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)}_{\text{가우시안}} \, \underbrace{q(\mathbf{x}_0 \mid \mathbf{x}_t)}_{\text{섞는 비율}} \, d\mathbf{x}_0 $$

<br>

- 가능한 원본 $$ \mathbf{x}_0 $$ 마다 가우시안이 하나씩 있고, 그것들을 $$ \mathbf{x}_0 $$ 의 가능성만큼 섞은 **가우시안 혼합 분포**입니다. 5.4절에서 본 것처럼 가우시안을 섞으면 봉우리가 여러 개인 분포도 만들어지므로, 일반적으로는 가우시안이 아닙니다. 마음대로 가우시안이라고 두면 안 되는 자리입니다.
- 하지만 **한 step이 충분히 작으면** 가우시안에 가까워집니다. 베이즈 정리로 $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \propto q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) \, q(\mathbf{x}_{t-1}) $$ 로 쓰고 log를 씌운 뒤, 모양을 모르는 $$ \log q(\mathbf{x}_{t-1}) $$ 를 $$ \mathbf{x}_t $$ 근처에서 1차 Taylor 전개합니다. 그 기울기를 $$ \mathbf{g} := \nabla_{\mathbf{x}_{t-1}} \log q(\mathbf{x}_{t-1}) \big\rvert_{\mathbf{x}_{t-1} = \mathbf{x}_t} $$ 로 쓰겠습니다.

<br>

- $$ \begin{aligned} \log q(\mathbf{x}_{t-1} \mid \mathbf{x}_t) & \approx - \frac{\lVert \mathbf{x}_t - \sqrt{\alpha_t} \mathbf{x}_{t-1} \rVert^2}{2 \beta_t} + \mathbf{g}^{\top}(\mathbf{x}_{t-1} - \mathbf{x}_t) + \text{const} \\ & = - \frac{\alpha_t}{2 \beta_t} \left[ \lVert \mathbf{x}_{t-1} \rVert^2 - 2 \left( \frac{\mathbf{x}_t}{\sqrt{\alpha_t}} + \frac{\beta_t}{\alpha_t} \mathbf{g} \right)^{\top} \mathbf{x}_{t-1} \right] + \text{const} \\ & = - \frac{\alpha_t}{2 \beta_t} \left\| \mathbf{x}_{t-1} - \left( \frac{\mathbf{x}_t}{\sqrt{\alpha_t}} + \frac{\beta_t}{\alpha_t} \mathbf{g} \right) \right\|^2 + \text{const} \end{aligned} $$

<br>

- 마지막 줄은 7.4절과 같은 제곱 완성입니다. $$ \mathbf{x}_{t-1} $$ 의 2차식이 되었으므로 가우시안이고, 평균과 분산을 바로 읽을 수 있습니다.

<br>

- $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \approx \mathcal{N} \left( \mathbf{x}_{t-1}; \; \frac{1}{\sqrt{\alpha_t}} \mathbf{x}_t + \frac{\beta_t}{\alpha_t} \mathbf{g}, \; \frac{\beta_t}{\alpha_t} \mathbf{I} \right) \tag{9.2} $$

<br>

- 1차 Taylor 전개는 **$$ \mathbf{x}_{t-1} $$ 이 $$ \mathbf{x}_t $$ 에서 멀리 떨어지지 않을 때**만 맞습니다. 한 step에서 움직이는 거리가 $$ \sqrt{\beta_t} $$ 정도이므로, 결국 $$ \beta_t $$ 가 작아야 한다는 조건이 됩니다.
- 얼마나 작아야 하는지 1차원에서 직접 계산해 보았습니다. 데이터는 $$ -1 $$ 과 $$ +1 $$ 근처에 절반씩 모여 있고(표준편차 0.1), $$ \bar{\alpha}_{t-1} = 0.8 $$ 인 시점에서 $$ \beta_t $$ 만 바꿨습니다. $$ x_t = 0 $$, 즉 어느 쪽에서 왔는지 가장 헷갈리는 위치에서 본 $$ q(x_{t-1} \mid x_t) $$ 입니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ddpm_gaussian_step.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 회색은 정답을 아는 상태에서 계산한 실제 역방향 분포, 파란 선은 평균과 분산을 똑같이 맞춘 가우시안, 주황 점선은 식 (9.2)입니다. **$$ \beta_t = 0.02 $$ 에서는 셋이 거의 겹칩니다.** $$ \beta_t = 0.3 $$ 이 되면 실제 분포에 봉우리가 두 개 생기기 시작합니다. "$$ -1 $$ 쪽에서 왔거나 $$ +1 $$ 쪽에서 왔다" 는 두 가능성이 갈라진 것입니다. $$ \beta_t = 0.7 $$ 에서는 가우시안이 정작 **아무것도 없는 한가운데를 가장 그럴듯하다고** 봅니다.

<br>

| $$ \beta_t $$ | 0.001 | 0.02 | 0.1 | 0.3 | 0.7 |
| --- | --- | --- | --- | --- | --- |
| 실제 분포와 가장 비슷한 가우시안의 KL | 0.000 | 0.000 | 0.020 | 0.082 | 0.141 |
| 실제 분포와 식 (9.2)의 KL | 0.000 | 0.011 | 0.072 | 0.089 | 0.323 |

<br>

- DDPM의 linear schedule에서 가장 큰 $$ \beta_t $$ 가 0.02입니다. 이 예에서 가우시안이라고 두어도 손해가 거의 없는 범위 안에 있습니다.

<br>

- 그래서 $$ \beta_t $$ 를 작게, $$ T = 1000 $$ 처럼 크게 잡아 이미지를 **조금씩** 망가뜨리고, 생성할 때도 **조금씩** 되돌리는 것입니다. 한 번에 크게 되돌리는 VAE가 어려웠던 이유와 정확히 반대입니다.

<br>

#### **노이즈 예측과 score**

<br>

- 식 (9.2)의 $$ \mathbf{g} $$ 처럼 log 밀도의 기울기를 `score` 라고 합니다. 밀도가 높아지는 방향을 가리키는 화살표입니다. 노이즈를 예측하는 네트워크가 사실은 이 화살표를 예측하고 있다는 것을 보이겠습니다. $$ q(\mathbf{x}_t) = \int q(\mathbf{x}_t \mid \mathbf{x}_0) \, p_{\text{data}}(\mathbf{x}_0) \, d\mathbf{x}_0 $$ 를 미분합니다.

<br>

- $$ \begin{aligned} \nabla_{\mathbf{x}_t} \log q(\mathbf{x}_t) & = \frac{\int \nabla_{\mathbf{x}_t} q(\mathbf{x}_t \mid \mathbf{x}_0) \, p_{\text{data}}(\mathbf{x}_0) \, d\mathbf{x}_0}{q(\mathbf{x}_t)} = \int \nabla_{\mathbf{x}_t} \log q(\mathbf{x}_t \mid \mathbf{x}_0) \, q(\mathbf{x}_0 \mid \mathbf{x}_t) \, d\mathbf{x}_0 \\ & = \mathbb{E} \left[ -\frac{\mathbf{x}_t - \sqrt{\bar{\alpha}_t} \mathbf{x}_0}{1 - \bar{\alpha}_t} \, \Big\vert \, \mathbf{x}_t \right] = - \frac{\mathbb{E} \left[ \boldsymbol{\epsilon} \mid \mathbf{x}_t \right]}{\sqrt{1 - \bar{\alpha}_t}} \end{aligned} $$

<br>

- 첫째 줄에서는 $$ \nabla q = q \, \nabla \log q $$ 와 베이즈 정리를, 둘째 줄에서는 가우시안의 log를 미분한 결과와 식 (6.2)를 썼습니다. 그런데 식 (8.5)는 제곱 오차이므로 최적의 네트워크는 조건부 평균 $$ \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t] $$ 를 출력합니다(1.3절의 식 (1.2)와 같은 이유입니다). 따라서 다음 관계가 성립합니다.

<br>

- $$ \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \approx - \sqrt{1 - \bar{\alpha}_t} \, \nabla_{\mathbf{x}_t} \log q(\mathbf{x}_t) $$

<br>

- **노이즈를 예측하는 것은 score를 예측하는 것과 같습니다.** 부호가 반대인 것도 자연스럽습니다. 노이즈의 반대 방향이 데이터가 있는 방향이기 때문입니다. 이 관점이 score-based model과 diffusion을 잇는 다리이고, 2편에서 조건을 더 강하게 따르도록 만드는 `classifier-free guidance` 를 유도할 때 다시 사용합니다.

<br>

### **9.4. Denoising 네트워크**

<br>

- $$ \boldsymbol{\epsilon}_\theta $$ 는 입력과 출력의 크기가 같아야 하므로 이미지에서는 `U-Net`을 사용합니다. DDPM의 U-Net은 원래의 segmentation U-Net과 비교해 두 가지가 다릅니다.
    - 각 해상도에 `Residual Block`을 쌓고, 저해상도($$ 16 \times 16 $$ 등) 부분에 `Self-Attention Block`을 섞습니다.
    - time step $$ t $$ 를 `sinusoidal embedding` → MLP로 벡터로 만든 뒤 **모든 Residual Block에 더해** 줍니다. 한 네트워크가 1000개의 노이즈 수준을 구분해야 하기 때문입니다.
- 이 글의 예제 1에서 사용할 U-Net을 그리면 다음과 같습니다. 왼쪽(encoder)에서 해상도를 줄이며 넓은 범위를 보고, 오른쪽(decoder)에서 다시 키웁니다. 해상도를 줄이는 동안 잃어버린 세부는 skip connection으로 옆에서 바로 가져옵니다. 출력이 노이즈, 즉 픽셀마다 다른 값이므로 이 통로가 특히 중요합니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/unet_structure.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- DDPM 논문의 CIFAR-10 모델(35.7M 파라미터)은 해상도 $$ 32 \to 16 \to 8 \to 4 $$ 마다 Residual Block 2개를 두고, $$ 16 \times 16 $$ 해상도에 self-attention을, 정규화로 GroupNorm을, 그리고 dropout 0.1을 사용합니다. self-attention은 feature map의 픽셀 하나하나를 토큰으로 보고 모든 위치 쌍의 관계를 계산합니다. 위 그림에서 $$ 16 \times 32 $$ 는 토큰이 512개라 쌍이 약 26만 개이지만, $$ 64 \times 128 $$ 에 넣으면 토큰이 8,192개, 쌍이 약 6,700만 개로 256배가 됩니다. 그래서 해상도가 낮은 곳에만 넣습니다.
- 이 글의 예제 1, 2는 같은 구조를 줄인 U-Net을 사용합니다. 해상도는 4단계(채널 배수 1, 2, 2, 4), 해상도마다 encoder 쪽 Residual Block 2개와 decoder 쪽 3개, 세 번째 해상도에 self-attention, GroupNorm, dropout 0.1이며, 기본 채널 64에서 17.2M 파라미터입니다. 예제 3과 2편의 예제 5는 같은 구조에서 입력과 출력의 채널 수, 기본 채널(96)만 바꿉니다.

<br>

### **9.5. 학습 설정과 EMA**

<br>

- DDPM 논문의 CIFAR-10 학습 설정과 이 글의 예제 1, 11장의 2D 점 실험을 비교하면 다음과 같습니다.

<br>

| 항목 | DDPM 논문 (CIFAR-10) | 예제 1 (전방 영상 $$ 64 \times 128 $$) | 2D 점 실험 (11장) |
| --- | --- | --- | --- |
| $$ T $$, schedule | 1000, linear | 1000, linear 또는 cosine | 1000, linear |
| 예측 대상 | $$ \boldsymbol{\epsilon} $$ | $$ \boldsymbol{\epsilon} $$ 또는 $$ \mathbf{v} $$ | $$ \boldsymbol{\epsilon} $$ |
| 모델 | U-Net 35.7M | U-Net 17.2M | MLP 0.35M |
| optimizer, lr | Adam, $$ 2 \times 10^{-4} $$ | AdamW, $$ 2 \times 10^{-4} $$ (처음 1000 step warmup), gradient clipping 1.0 | Adam, $$ 10^{-3} $$ (cosine decay) |
| batch, 학습 step | 128, 800k | 128, 60k | 2048, 12k |
| EMA | decay 0.9999 | decay 0.9995 | 없음 |
| 기타 | dropout 0.1, 좌우 반전 | dropout 0.1, 좌우 반전 | - |

<br>

- `EMA(Exponential Moving Average)` 는 학습 중인 가중치의 지수 이동 평균을 따로 보관해 두었다가 샘플링할 때만 쓰는 방법입니다. diffusion은 샘플 하나를 만들 때 네트워크를 수백~수천 번 연속으로 통과하므로 작은 오차도 누적됩니다. iteration마다 흔들리는 가중치보다 평균 낸 가중치가 더 안정적인 샘플을 만들기 때문에 이미지 diffusion에서는 거의 표준처럼 사용합니다. 2D 점 실험은 2차원이라 EMA 없이도 충분했습니다.
- 구현에서 자주 보는 한 가지 차이도 짚고 넘어가겠습니다. 많은 구현은 식 (9.1)처럼 $$ t = 1 $$ 을 따로 분기하지 않고 모든 step에서 $$ \sqrt{\tilde{\beta}_t} \, \mathbf{z} $$ 를 더합니다. $$ \tilde{\beta}_1 = \beta_1(1 - \bar{\alpha}_0) / (1 - \bar{\alpha}_1) = 0 $$ 이므로 결과는 같습니다.

<br>

### **9.6. 정리 : VAE와 DDPM**

<br>

- 지금까지의 내용을 5.4절의 "뽑는 방법" 으로 다시 정리해 보겠습니다. DDPM이 정의하는 이미지의 분포도 latent를 모두 적분해 없앤 marginal입니다.

<br>

- $$ p_\theta(\mathbf{x}_0) = \int p_\theta(\mathbf{x}_{0:T}) \, d\mathbf{x}_{1:T} = \int p(\mathbf{x}_T) \, p_\theta(\mathbf{x}_{T-1} \mid \mathbf{x}_T) \cdots p_\theta(\mathbf{x}_1 \mid \mathbf{x}_2) \, p_\theta(\mathbf{x}_0 \mid \mathbf{x}_1) \, d\mathbf{x}_{1:T} $$

<br>

- 이 적분을 계산할 수는 없지만 여기서 **뽑는 것**은 쉽습니다. 5.4절의 ancestral sampling처럼 $$ \mathbf{x}_T $$ 부터 차례로 뽑고, 중간의 $$ \mathbf{x}_{T-1}, \ldots, \mathbf{x}_1 $$ 을 버리고 $$ \mathbf{x}_0 $$ 만 남기면 됩니다. 9.1절의 알고리즘이 정확히 이것입니다. 그래서 매 step의 결과를 순서대로 이어서 뽑기만 해도 최종 $$ \mathbf{x}_0 $$ 가 $$ p_\theta(\mathbf{x}_0) $$ 를 따릅니다.

<br>

|  | VAE | DDPM |
| --- | --- | --- |
| latent | $$ \mathbf{z} $$ 하나 (저차원) | $$ \mathbf{x}_1, \ldots, \mathbf{x}_T $$ (이미지와 같은 크기) |
| 생성 | $$ \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 를 뽑고 한 번에 변환 | $$ \mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 를 뽑고 $$ T $$ 번에 걸쳐 변환 |
| encoder | 학습하는 신경망 $$ q_\phi $$ | 고정된 노이즈 추가 $$ q $$ |
| loss | ELBO | 가중치를 바꾼 ELBO ($$ L_{\text{simple}} $$) |
| 신경망이 맞히는 것 | 이미지 | 섞인 노이즈 |
| 신경망 호출 (생성 1장) | 1번 | $$ T $$ 번 |

<br>

- 차이를 한 줄로 줄이면 **한 번에 가느냐, 나눠서 가느냐**입니다. 나눠서 가면 각 step의 역방향이 가우시안에 가까워져 가정이 맞고, 신경망은 매번 쉬운 문제를 풉니다. 대신 신경망을 1000번 불러야 합니다. 이 비용을 줄이는 것이 다음 장의 주제입니다.

<br>

## **10. DDIM : 같은 모델, 다른 샘플링**

<br>

- DDPM은 $$ T = 1000 $$ 번 네트워크를 통과해야 이미지 한 장이 나옵니다. 9.3절에서 본 것처럼 step을 크게 건너뛰면 가우시안 근사가 깨지므로 DDPM 식 그대로는 건너뛸 수 없습니다.
- `DDIM(Denoising Diffusion Implicit Models)` 은 **학습된 DDPM 모델을 그대로 쓰면서** step을 건너뛰는 방법입니다. 다시 학습할 필요가 없습니다.

<br>

- 논문 설명 영상 : Denoising Diffusion Implicit Models

<br>
<center><iframe src="https://www.youtube.com/embed/0J-woAnfJ5Y" title="Denoising Diffusion Implicit Models" width="800" height="450" style="border:0; max-width:100%;" allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen loading="lazy"></iframe></center>
<br>

### **10.1. 학습은 marginal만 사용했다**

<br>

- 식 (8.5)를 다시 보면 학습에 쓰인 것은 **$$ q(\mathbf{x}_t \mid \mathbf{x}_0) $$ 하나뿐**입니다. $$ q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) $$ 의 Markov chain 구조는 ELBO를 유도할 때만 쓰였고 최종 loss에는 남아 있지 않습니다.
- 따라서 **marginal $$ q(\mathbf{x}_t \mid \mathbf{x}_0) $$ 만 같다면** forward process를 다른 것으로 바꿔도 같은 $$ L_{\text{simple}} $$, 같은 $$ \boldsymbol{\epsilon}_\theta $$ 를 얻습니다. DDIM은 이 자유도를 이용해 건너뛰기 좋은 과정을 새로 설계합니다.
- 가장 간단한 설계는 **노이즈를 하나만 뽑아 모든 $$ t $$ 가 나눠 쓰는 것**입니다. 두 forward process를 나란히 놓으면 다음과 같습니다.

<br>

- $$ \text{DDPM : } \; \mathbf{x}_t = \sqrt{\alpha_t} \, \mathbf{x}_{t-1} + \sqrt{1 - \alpha_t} \, \boldsymbol{\epsilon}_t \qquad \text{vs} \qquad \text{DDIM : } \; \mathbf{x}_t = \sqrt{\bar{\alpha}_t} \, \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \, \boldsymbol{\epsilon}_{\text{fix}} $$

<br>

- DDPM은 step마다 새 노이즈 $$ \boldsymbol{\epsilon}_t $$ 를 뽑고, DDIM은 처음에 뽑은 값 $$ \boldsymbol{\epsilon}_{\text{fix}} $$ 하나를 끝까지 씁니다. "같은 분포에서 뽑는다" 가 아니라 "**같은 값**을 쓴다" 는 뜻입니다. 2차원의 점 하나에 두 과정을 적용해 보았습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ddim_forward_paths.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 왼쪽에서 DDPM은 이리저리 헤매고 DDIM은 매끄러운 선을 그립니다. 경로는 전혀 다릅니다. 그런데 오른쪽처럼 같은 시점 $$ t = 300 $$ 에 멈춰 10만 번 반복한 분포를 보면 **둘이 똑같고, 식 (6.2)와도 일치합니다**(표준편차 이론값 0.777, DDPM 0.777, DDIM 0.775). 학습에는 이 분포만 쓰이므로, DDPM 방식으로 학습한 네트워크를 DDIM에서 그대로 쓸 수 있습니다.

<br>

- 건너뛰기가 가능해지는 것도 이 식에서 바로 보입니다. $$ \mathbf{x}_t $$ 에 섞인 노이즈를 알면 $$ \mathbf{x}_0 $$ 를 구할 수 있고, 같은 노이즈로 **어떤 시점이든** 바로 만들 수 있습니다. 예를 들어 10 step 아래로 내려가려면,

<br>

- $$ \mathbf{x}_0 = \frac{\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t} \, \boldsymbol{\epsilon}_{\text{fix}}}{\sqrt{\bar{\alpha}_t}} \quad \Rightarrow \quad \mathbf{x}_{t-10} = \sqrt{\bar{\alpha}_{t-10}} \left( \frac{\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t} \, \boldsymbol{\epsilon}_{\text{fix}}}{\sqrt{\bar{\alpha}_t}} \right) + \sqrt{1 - \bar{\alpha}_{t-10}} \, \boldsymbol{\epsilon}_{\text{fix}} $$

<br>

- 생성할 때는 $$ \boldsymbol{\epsilon}_{\text{fix}} $$ 를 모르므로 학습된 $$ \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) $$ 를 넣습니다. 이것이 DDIM의 핵심이고, 이제 새 노이즈를 섞는 정도까지 조절할 수 있게 일반화하겠습니다.

<br>

### **10.2. marginal을 유지하는 역방향 분포 설계**

<br>

- 8.4절의 해석을 떠올리면, 역방향 한 step은 "$$ \mathbf{x}_0 $$ 를 안다고 할 때의 분포 $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) $$" 로 정해집니다. DDIM은 이 분포를 다음과 같이 파라미터 $$ \sigma_t $$ 를 가진 가족으로 정의합니다.

<br>

- $$ \begin{aligned} q_\sigma(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) & = \mathcal{N} \left( \mathbf{x}_{t-1}; \; \mathbf{m}_t, \; \sigma_t^2 \mathbf{I} \right) \\ \mathbf{m}_t & = \sqrt{\bar{\alpha}_{t-1}} \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_{t-1} - \sigma_t^2} \cdot \frac{\mathbf{x}_t - \sqrt{\bar{\alpha}_t} \mathbf{x}_0}{\sqrt{1 - \bar{\alpha}_t}} \end{aligned} \tag{10.1} $$

<br>

- 식 (10.1)의 평균에 있는 $$ (\mathbf{x}_t - \sqrt{\bar{\alpha}_t} \mathbf{x}_0) / \sqrt{1 - \bar{\alpha}_t} $$ 는 식 (6.2)에 의해 $$ \mathbf{x}_t $$ 에 들어 있는 바로 그 노이즈 $$ \boldsymbol{\epsilon} $$ 입니다. 즉 식 (10.1)은 "**$$ \mathbf{x}_t $$ 를 만들 때 썼던 노이즈를 $$ \sqrt{1 - \bar{\alpha}_{t-1} - \sigma_t^2} $$ 만큼 재사용하고, 부족한 분산 $$ \sigma_t^2 $$ 만 새 노이즈로 채운다**" 는 뜻입니다. $$ \sigma_t = 0 $$ 이면 10.1절의 식이 됩니다.
- 이 설계가 marginal을 유지하는 지 $$ T $$ 에서부터 내려가는 귀납법으로 확인해 보겠습니다. $$ \mathbf{x}_t = \sqrt{\bar{\alpha}_t} \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon} $$ 이라고 가정하고 식 (10.1)에서 뽑으면,

<br>

- $$ \mathbf{x}_{t-1} = \sqrt{\bar{\alpha}_{t-1}} \mathbf{x}_0 + \underbrace{\sqrt{1 - \bar{\alpha}_{t-1} - \sigma_t^2} \, \boldsymbol{\epsilon} + \sigma_t \mathbf{z}}_{\text{분산 } (1 - \bar{\alpha}_{t-1} - \sigma_t^2) + \sigma_t^2 \, = \, 1 - \bar{\alpha}_{t-1}}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) $$

<br>

- $$ \boldsymbol{\epsilon} $$ 과 $$ \mathbf{z} $$ 가 독립이므로 분산이 더해지고, $$ \sigma_t^2 $$ 은 빼고 더해져서 사라집니다. 따라서 **어떤 $$ \sigma_t $$ 를 고르더라도** $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_0) = \mathcal{N}(\sqrt{\bar{\alpha}_{t-1}} \mathbf{x}_0, (1 - \bar{\alpha}_{t-1}) \mathbf{I}) $$ 가 유지됩니다.

<br>

#### **DDIM은 Markov chain이 아니다**

<br>

- DDIM을 `non-Markovian` 이라고 부르는 이유를 $$ \sigma_t = 0 $$ 일 때 확인해 보겠습니다. Markov라면 $$ \mathbf{x}_t $$ 를 알 때 $$ \mathbf{x}_{t+1} $$ 을 더 알려 줘도 $$ \mathbf{x}_{t-1} $$ 의 분포가 달라지지 않아야 합니다. 그런데 두 시점을 모두 알면 식이 두 개 생깁니다.

<br>

- $$ \mathbf{x}_t = \sqrt{\bar{\alpha}_t} \, \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \, \boldsymbol{\epsilon}_{\text{fix}}, \qquad \mathbf{x}_{t+1} = \sqrt{\bar{\alpha}_{t+1}} \, \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_{t+1}} \, \boldsymbol{\epsilon}_{\text{fix}} $$

<br>

- 모르는 것은 $$ \mathbf{x}_0 $$ 와 $$ \boldsymbol{\epsilon}_{\text{fix}} $$ 두 개이고 식도 두 개입니다. 신호 계수는 $$ t $$ 가 커질수록 작아지고 노이즈 계수는 커지므로 두 식은 서로 배수가 아니며, 해가 하나로 정해집니다.

<br>

- $$ \mathbf{x}_0 = \frac{\sqrt{1 - \bar{\alpha}_{t+1}} \, \mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t} \, \mathbf{x}_{t+1}}{\sqrt{\bar{\alpha}_t} \sqrt{1 - \bar{\alpha}_{t+1}} - \sqrt{\bar{\alpha}_{t+1}} \sqrt{1 - \bar{\alpha}_t}} $$

<br>

- $$ \mathbf{x}_0 $$ 와 $$ \boldsymbol{\epsilon}_{\text{fix}} $$ 가 정해지면 $$ \mathbf{x}_{t-1} $$ 도 한 점으로 확정됩니다. 반면 $$ \mathbf{x}_t $$ 하나만 알 때는 가능한 $$ (\mathbf{x}_0, \boldsymbol{\epsilon}_{\text{fix}}) $$ 의 조합이 많아서 $$ \mathbf{x}_{t-1} $$ 은 여전히 불확실합니다. 두 분포가 다르므로 Markov chain이 아닙니다.
- 흔히 "non-Markovian이라서 건너뛸 수 있다" 고 줄여 말하는데, 정확한 이유는 앞의 두 가지입니다. 학습이 marginal만 사용했고, 새로 설계한 과정이 **모든 시점의 marginal을 그대로 유지**하기 때문입니다. 중간 시점을 거치지 않아도 도착한 곳의 분포가 학습 때 본 것과 같습니다.

<br>

- 생성할 때는 모르는 $$ \mathbf{x}_0 $$ 를 $$ \hat{\mathbf{x}}_0 $$ (식 (8.6)) 로, $$ \boldsymbol{\epsilon} $$ 을 $$ \boldsymbol{\epsilon}_\theta $$ 로 바꿉니다.

<br>

- $$ \mathbf{x}_{t-1} = \underbrace{\sqrt{\bar{\alpha}_{t-1}} \, \hat{\mathbf{x}}_0}_{\text{predicted } \mathbf{x}_0} + \underbrace{\sqrt{1 - \bar{\alpha}_{t-1} - \sigma_t^2} \, \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)}_{\text{direction pointing to } \mathbf{x}_t} + \underbrace{\sigma_t \mathbf{z}}_{\text{random noise}} \tag{10.2} $$

<br>

### **10.3. σₜ를 고르는 방법 : η**

<br>

- $$ \sigma_t = 0 $$ 이면 같은 $$ \mathbf{x}_T $$ 에서 항상 같은 이미지가 나옵니다. 반대로 새 이미지를 다양하게 만들고 싶다면 새 노이즈를 조금 섞는 것이 도움이 됩니다. DDIM은 섞는 양 $$ \sigma_t $$ 를 계수 $$ \eta $$ 하나로 조절합니다.

<br>

- $$ \sigma_t = \eta \sqrt{\frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}} \sqrt{1 - \frac{\bar{\alpha}_t}{\bar{\alpha}_{t-1}}} \tag{10.3} $$

<br>

- **$$ \eta = 1 $$ 이면 DDPM과 같습니다.** 증명해 보겠습니다. 먼저 $$ \bar{\alpha}_t / \bar{\alpha}_{t-1} = \alpha_t $$ 이므로 $$ \sigma_t^2 = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t} \beta_t = \tilde{\beta}_t $$ 입니다. 이를 식 (10.2)에 넣고 $$ \hat{\mathbf{x}}_0 $$ 를 식 (8.6)으로 풀어 $$ \mathbf{x}_t $$ 와 $$ \boldsymbol{\epsilon}_\theta $$ 로 묶습니다.

<br>

- $$ \begin{aligned} \mathbf{x}_{t-1} & = \sqrt{\bar{\alpha}_{t-1}} \left( \frac{\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t} \, \boldsymbol{\epsilon}_\theta}{\sqrt{\bar{\alpha}_t}} \right) + \sqrt{1 - \bar{\alpha}_{t-1} - \tilde{\beta}_t} \, \boldsymbol{\epsilon}_\theta + \sqrt{\tilde{\beta}_t} \, \mathbf{z} \\ & = \frac{1}{\sqrt{\alpha_t}} \mathbf{x}_t + \left( -\frac{\sqrt{1 - \bar{\alpha}_t}}{\sqrt{\alpha_t}} + \sqrt{1 - \bar{\alpha}_{t-1} - \tilde{\beta}_t} \right) \boldsymbol{\epsilon}_\theta + \sqrt{\tilde{\beta}_t} \, \mathbf{z} \end{aligned} $$

<br>

- $$ \mathbf{x}_t $$ 의 계수와 노이즈 항은 이미 식 (9.1)과 같습니다. 괄호 안만 정리하면 됩니다. 제곱근 안을 먼저 통분합니다.

<br>

- $$ \begin{aligned} 1 - \bar{\alpha}_{t-1} - \tilde{\beta}_t & = \frac{(1 - \bar{\alpha}_{t-1})(1 - \bar{\alpha}_t) - \beta_t(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t} = \frac{(1 - \bar{\alpha}_{t-1})(1 - \beta_t - \bar{\alpha}_t)}{1 - \bar{\alpha}_t} \\ & = \frac{(1 - \bar{\alpha}_{t-1})(\alpha_t - \alpha_t \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t} = \frac{\alpha_t(1 - \bar{\alpha}_{t-1})^2}{1 - \bar{\alpha}_t} \end{aligned} $$

<br>

- 완전제곱이 되어 제곱근이 풀립니다. 괄호에 넣고 분모를 $$ \sqrt{\alpha_t} \sqrt{1 - \bar{\alpha}_t} $$ 로 맞추면,

<br>

- $$ -\frac{\sqrt{1 - \bar{\alpha}_t}}{\sqrt{\alpha_t}} + \frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{\sqrt{1 - \bar{\alpha}_t}} = \frac{-(1 - \bar{\alpha}_t) + \alpha_t - \bar{\alpha}_t}{\sqrt{\alpha_t} \sqrt{1 - \bar{\alpha}_t}} = \frac{\alpha_t - 1}{\sqrt{\alpha_t} \sqrt{1 - \bar{\alpha}_t}} = -\frac{\beta_t}{\sqrt{\alpha_t} \sqrt{1 - \bar{\alpha}_t}} $$

<br>

- 이 되어 식 (9.1)과 똑같아집니다. 단, 이 동치는 **한 step씩 내려갈 때만** 성립합니다. 증명에서 $$ \bar{\alpha}_t / \bar{\alpha}_{t-1} = \alpha_t $$ 를 썼기 때문입니다. 건너뛸 때 $$ \eta = 1 $$ 로 두면 노이즈를 섞는 방식만 DDPM과 비슷할 뿐입니다.
- **$$ \eta = 0 $$ 이면 $$ \sigma_t = 0 $$ 이 되어 완전히 결정론적**입니다. 이것이 원래 의미의 DDIM입니다.
- $$ 0 < \eta < 1 $$ 이면 그 사이입니다.

<br>

### **10.4. Step 건너뛰기**

<br>

- 10.2절의 논리는 $$ t - 1 $$ 과 $$ t $$ 가 인접할 필요가 없습니다. 방문할 time step의 부분 수열 $$ 0 = \tau_0 < \tau_1 < \cdots < \tau_S = T $$ 를 정하고 식 (10.2), (10.3)의 $$ t, t - 1 $$ 을 $$ \tau_i, \tau_{i-1} $$ 로 바꾸기만 하면 됩니다. marginal이 유지되는 것은 그대로이기 때문입니다.
- 마지막 step에서 $$ \tau_0 = 0 $$ 이면 $$ \bar{\alpha}_0 = 1 $$ 이므로 식 (10.3)에서 $$ \sigma = 0 $$, 식 (10.2)에서 $$ \mathbf{x}_0 = \hat{\mathbf{x}}_0 $$ 가 됩니다. DDPM처럼 마지막 step을 따로 처리할 필요가 없습니다.
- 생성 순서를 정리하면 다음과 같습니다.
    - $$ \mathbf{x}_{\tau_S} = \mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 를 뽑습니다.
    - $$ \mathbf{x}_{\tau_i} $$ 를 네트워크에 넣어 $$ \boldsymbol{\epsilon}_\theta(\mathbf{x}_{\tau_i}, \tau_i) $$ 를 예측합니다.
    - 식 (8.6)으로 $$ \hat{\mathbf{x}}_0 $$ 를 추정합니다.
    - 식 (10.2)로 $$ \mathbf{x}_{\tau_{i-1}} $$ 을 만듭니다.
    - $$ i = S, S-1, \ldots, 1 $$ 에 대해 반복합니다.
- 다른 자료에서는 건너뛴 구간의 $$ \beta $$ 를 $$ 1 - \bar{\alpha}_{\tau_i} / \bar{\alpha}_{\tau_{i-1}} $$ 로 새로 정의해서 쓰기도 합니다. 식 (10.3)의 둘째 제곱근 안에 있는 값이 바로 이것입니다. 원래의 $$ \beta_{\tau_i} $$ 와 다른 값이므로, 구현할 때 `betas` 배열에서 그대로 꺼내 쓰면 틀립니다.

<br>

```python
@torch.no_grad()
def ddim_sample(model, xT, S, eta=0.0, spacing="uniform", zs=None):
    if spacing == "uniform":
        taus = torch.linspace(0, T, S + 1).round().long()            # tau_0 = 0, ..., tau_S = T
    else:   # "quad" : 작은 t 쪽에 step을 촘촘하게
        taus = (torch.linspace(0, math.sqrt(T), S + 1) ** 2).round().long()
    x = xT
    for i in range(S, 0, -1):
        t, t_prev = taus[i], taus[i - 1]
        a_t, a_prev = ab(t), ab(t_prev)                               # ab(0) = 1
        eps = model(x, torch.full((x.shape[0],), int(t)))
        x0_hat = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()             # 식 (8.6)
        sigma = eta * ((1 - a_prev) / (1 - a_t)).sqrt() * (1 - a_t / a_prev).sqrt()   # 식 (10.3)
        z = torch.randn_like(x) if zs is None else zs[int(t)]
        x = a_prev.sqrt() * x0_hat + (1 - a_prev - sigma**2).sqrt() * eps + sigma * z   # 식 (10.2)
    return x
```

<br>

- $$ \tau $$ 를 고르는 방법은 구현마다 조금씩 다릅니다. $$ T $$ 부터 1까지 $$ S $$ 개를 고른 뒤 마지막에 0을 붙이는 방식, 0부터 고르는 방식 등이 있으며(diffusers의 `timestep_spacing` 옵션이 이 차이입니다), 식 (10.2)와 $$ \bar{\alpha}_0 = 1 $$ 처리는 모두 같습니다. 11장에서 보듯이 step 수가 적을 때는 이 선택이 결과에 큰 영향을 줍니다.

<br>

### **10.5. DDIM이 이미지 편집에 중요한 이유**

<br>

- "맑은 낮의 도로 사진을 같은 구도의 비 오는 밤 사진으로 바꾸기" 같은 편집은 원본에 노이즈를 **적당히** 더한 $$ \mathbf{x}_{t_0} $$ 에서 출발해 새 조건(프롬프트)으로 denoising 하는 방식으로 할 수 있습니다. 노이즈를 너무 많이 더하면 원본의 구도가 사라지고, 너무 적게 더하면 바뀌지 않습니다.
- 이 방식 자체는 DDPM 샘플링으로도 가능합니다. DDIM($$ \eta = 0 $$)이 특히 유용한 이유는 **결정론적**이라는 점입니다.
    - 식 (10.2)를 $$ \mathbf{x}_0 \to \mathbf{x}_T $$ 방향으로 거꾸로 적용하면(`DDIM inversion`) 원본을 거의 그대로 복원하는 $$ \mathbf{x}_T $$ 를 찾을 수 있습니다. 이 $$ \mathbf{x}_T $$ 에서 조건만 바꿔 생성하면 바꾸고 싶은 부분 이외의 구조가 잘 유지됩니다.
    - 같은 $$ \mathbf{x}_T $$ 에서 조건만 조금씩 바꿔도 결과가 연속적으로 변하므로 편집 결과를 비교하기 쉽습니다.
- 더하는 노이즈의 양에 따라 결과가 어떻게 달라지는지, inversion이 정말 나머지를 유지하는지는 11.1절에서 2D 점으로 직접 확인합니다.
- 반대로 새로운 이미지를 **다양하게** 생성하는 것이 목적이라면 $$ \eta > 0 $$ 으로 확률성을 넣는 선택도 의미가 있습니다.

<br>

## **11. 2D 점 분포로 보는 DDPM과 DDIM**

<br>

- 이미지 대신 **2차원 점**으로 diffusion을 학습하면 CPU에서 몇 분 안에 학습이 끝나고, 분포 전체와 샘플링 경로를 그림 한 장으로 볼 수 있습니다.
- 데이터로는 BEV 평면 위 3개의 휘어진 차선에서 뽑은 점 $$ \mathbf{x}_0 = (u, v) \in \mathbb{R}^2 $$ 를 사용합니다. `MapTR` 계열에서 차선 polyline을 구성하는 점 하나를 떠올리시면 됩니다. 분포가 3개의 얇은 곡선으로 나뉘어 있어서 **다봉(multi-modal) 분포를 잘 생성하는 지** 확인하기 좋습니다.

<br>

```python
import math, os, sys, time
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
LANE_OFFSETS = torch.tensor([-0.6, 0.0, 0.6])

def lane_curve(u, offset):
    return offset + 0.2 * torch.sin(math.pi * u)

def sample_lanes(n):
    k = torch.randint(0, 3, (n,))
    u = torch.rand(n) * 2 - 1                                  # 진행 방향 좌표 [-1, 1]
    v = lane_curve(u, LANE_OFFSETS[k]) + 0.01 * torch.randn(n)  # 횡방향 좌표
    return torch.stack([u, v], dim=1)

def lane_residual(x):
    """가장 가까운 차선까지의 세로 거리 (샘플 품질 지표)"""
    u, v = x[:, 0:1], x[:, 1:2]
    return (v - lane_curve(u, LANE_OFFSETS[None, :])).abs().min(dim=1).values

T = 1000
betas = torch.linspace(1e-4, 0.02, T)
alphas = 1 - betas
alpha_bars = torch.cumprod(alphas, dim=0)
alpha_bars_prev = torch.cat([torch.ones(1), alpha_bars[:-1]])
beta_tildes = betas * (1 - alpha_bars_prev) / (1 - alpha_bars)

def ab(t):
    """alpha_bar_t, t = 0 이면 1"""
    t = torch.as_tensor(t).view(-1)
    return torch.where(t == 0, torch.ones(t.shape), alpha_bars[(t - 1).clamp(min=0)])

def timestep_embedding(t, dim=64):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)

class EpsMLP(nn.Module):
    def __init__(self, hidden=256, tdim=64):
        super().__init__()
        self.tdim = tdim
        self.t_mlp = nn.Sequential(nn.Linear(tdim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.inp = nn.Linear(2, hidden)
        self.blocks = nn.ModuleList([nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(4)])
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2))

    def forward(self, x, t):
        h = self.inp(x)
        temb = self.t_mlp(timestep_embedding(t, self.tdim))
        for blk in self.blocks:
            h = h + blk(h + temb)          # time embedding을 모든 block에 더함
        return self.out(h)

model = EpsMLP()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
n_iters, batch = 12000, 2048
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_iters)
for it in range(n_iters):
    x0 = sample_lanes(batch)
    t = torch.randint(1, T + 1, (batch,))
    eps = torch.randn_like(x0)
    a = ab(t)[:, None]
    xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
    loss = ((eps - model(xt, t)) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
```

<br>

- 샘플러는 9.1절의 `ddpm_sample` 과 10.4절의 `ddim_sample` 을 그대로 사용합니다. 학습은 2코어 CPU에서 약 7분 걸렸습니다. 전체 코드는 위 코드에 두 샘플러를 붙인 것이 전부입니다.

<br>

- 먼저 forward process를 보면 $$ t = 150 $$ 정도에서 3개의 차선 구조가 거의 사라지고 $$ t = 400 $$ 이후는 $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 와 구분이 어렵습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/4.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 같은 $$ \mathbf{x}_T $$ 4,000개에서 출발하여 샘플러 별로 생성한 결과입니다. 검은 선은 실제 차선, `mean residual`은 각 샘플에서 가장 가까운 차선까지의 평균 거리입니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/5.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

| 샘플러 | 네트워크 호출 수 | mean residual | 차선 ±0.03 이내 비율 | 진행 방향 표준편차 |
| --- | --- | --- | --- | --- |
| 실제 데이터 | - | 0.0081 | 0.996 | 0.573 |
| DDPM | 1000 | 0.0063 | 0.999 | 0.579 |
| DDPM, 평균만 사용 | 1000 | 0.0010 | 1.000 | **0.004** |
| DDIM, $$ S = 50 $$, $$ \eta = 0 $$ | 50 | 0.0123 | 0.939 | 0.557 |
| DDIM, $$ S = 50 $$, $$ \eta = 1 $$ | 50 | 0.0132 | 0.930 | 0.542 |
| DDIM, $$ S = 10 $$, $$ \eta = 0 $$, uniform | 10 | 0.1371 | 0.116 | 0.466 |
| DDIM, $$ S = 10 $$, $$ \eta = 0 $$, quad | 10 | 0.0164 | 0.899 | 0.514 |
| DDIM, $$ S = 2 $$, $$ \eta = 0 $$ | 2 | 0.0634 | 0.264 | 0.100 |

<br>

- 결과에서 읽을 수 있는 내용은 다음과 같습니다.
    - **DDPM 1000 step**은 3개의 차선을 고르게, 차선 두께까지 데이터와 비슷하게 생성합니다.
    - **평균만 사용**하면 residual은 가장 작지만 표준편차가 0.004로 모든 샘플이 한 점에 모였습니다. 9.2절에서 설명한 분산 부족이 누적된 결과이며, residual 같은 단일 지표만 보면 이런 붕괴(mode collapse)를 놓칠 수 있다는 점도 보여줍니다.
    - **DDIM 50 step**은 20배 빠르면서 대부분의 샘플을 차선 위에 생성합니다. 차선 사이에 흩어진 점이 조금 보이는데, 건너뛰기에 따른 근사 오차입니다.
    - **DDIM 10 step**은 time step을 균일하게 나누면(uniform) 결과가 크게 망가지지만, 작은 $$ t $$ 쪽에 step을 몰아주면(quad) 거의 50 step 수준으로 돌아옵니다. 6.3절의 SNR 그래프를 보면 $$ t > 675 $$ 구간은 SNR이 $$ 10^{-2} $$ 아래라서 이미 노이즈와 거의 구분되지 않습니다. uniform은 10번의 네트워크 호출 중 4번($$ t = 1000, 900, 800, 700 $$)을 그 구간에 쓰지만, quad는 2번만 쓰고 $$ \tau = \{0, 10, 40, 90, 160, 250, 360, 490, 640, 810, 1000\} $$ 으로 세부 구조가 결정되는 작은 $$ t $$ 구간에 step을 몰아줍니다.
    - **DDIM 2 step**은 첫 step의 $$ \hat{\mathbf{x}}_0 $$ 가 데이터의 평균 근처라서 중앙에 몰린 결과가 나옵니다.

<br>

- 아래는 같은 $$ \mathbf{x}_T $$ (네모) 3개에서 출발한 reverse process의 경로입니다(별이 $$ \mathbf{x}_0 $$).

<br>
<center><img src="../assets/img/dl/concept/diffusion/6.png" alt="Drawing" style="width: 900px;"/></center>
<br>

- DDPM은 매 step 새 노이즈를 더하므로 경로가 크게 요동치며, 같은 $$ \mathbf{x}_T $$ 에서 출발해도 실행할 때마다 다른 차선에 도착할 수 있습니다. DDIM($$ \eta = 0 $$)은 매끄러운 곡선을 따라 가장 가까운 차선으로 이동하며 항상 같은 점에 도착합니다.
- 마지막으로 10.3절의 두 주장을 숫자로 확인합니다.

<br>

```python
xs = torch.randn(256, 2)
zs = {t: torch.randn(256, 2) for t in range(1, T + 1)}      # 두 샘플러에 같은 노이즈 z_t 사용
a = ddpm_sample(model, xs, zs=zs)
b = ddim_sample(model, xs, T, eta=1.0, zs=zs)
print((a - b).abs().max())          # 5.63e-05  (float32 반올림 오차 수준) -> eta=1, 한 step씩이면 DDPM과 동일
c1, c2 = ddim_sample(model, xs, 50, 0.0), ddim_sample(model, xs, 50, 0.0)
print((c1 - c2).abs().max())        # 0.0  -> eta=0 은 결정론적
```

<br>

### **11.1. 점 하나로 보는 이미지 편집 : DDPM과 DDIM inversion**

<br>

- 10.5절에서 DDIM inversion을 쓰면 바꾸고 싶은 부분 외에는 잘 유지된다고 했습니다. 2D 점에서 확인해 보겠습니다. 점은 **어느 차선인지**와 **도로를 따라 어디쯤인지($$ u $$)** 두 가지로 정해집니다. "차선만 1번에서 3번으로 바꾸고 위치 $$ u $$ 는 그대로 두라" 는 것이 편집 과제입니다. 사진에서 "차 색만 바꾸고 나머지는 그대로 두라" 는 요청과 같은 구조입니다.
- 차선을 지정하려면 조건이 필요하므로, 앞의 MLP에 차선 번호를 입력으로 하나 추가해 다시 학습했습니다(time embedding에 차선 임베딩을 더합니다. 조건을 넣는 방법은 2편에서 자세히 다룹니다). 1번 차선 위의 점 4,000개를 세 가지 방법으로 편집합니다.
    - **새 노이즈 + DDPM** : 원본에 $$ t $$ 만큼 새 노이즈를 섞고, 조건을 3번 차선으로 바꿔 DDPM으로 되돌립니다.
    - **새 노이즈 + DDIM** : 노이즈를 섞는 것은 같고, DDIM($$ \eta = 0 $$)으로 되돌립니다.
    - **DDIM inversion + DDIM** : 노이즈를 뽑지 않고, 원래 조건(1번 차선)으로 식 (10.2)를 거꾸로 적용해 $$ \mathbf{x}_t $$ 를 찾은 뒤, 조건만 바꿔 DDIM으로 되돌립니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/lane_edit.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 왼쪽과 가운데 그림에서 아래가 원본, 위가 편집 결과이고, 색은 **원본의 위치 $$ u $$** 입니다. 위치가 지켜졌다면 위쪽에서도 색이 왼쪽부터 오른쪽으로 순서대로 이어져야 합니다. DDPM은 차선은 옮겼지만 색이 뒤섞였고, inversion은 색의 순서가 그대로입니다.

<br>

| 되돌아간 시점 $$ t $$ | 100 | 200 | 300 | 600 | 1000 |
| --- | --- | --- | --- | --- | --- |
| **3번 차선에 도착한 비율** | | | | | |
| 새 노이즈 + DDPM | 100% | 100% | 100% | 100% | 100% |
| 새 노이즈 + DDIM | 63% | 97% | 99% | 100% | 100% |
| DDIM inversion + DDIM | 65% | 98% | 100% | 100% | 100% |
| **위치 $$ u $$ 가 바뀐 평균 거리** | | | | | |
| 새 노이즈 + DDPM | 0.34 | 0.50 | 0.59 | 0.66 | 0.66 |
| 새 노이즈 + DDIM | 0.29 | 0.41 | 0.49 | 0.64 | 0.67 |
| DDIM inversion + DDIM | 0.21 | 0.16 | 0.11 | 0.03 | **0.006** |

<br>

- **새 노이즈를 섞으면 위치를 지키기 어렵습니다.** $$ t $$ 가 커질수록 위치를 더 많이 잃습니다. 아무 위치나 고를 때의 평균 거리가 0.67이므로, $$ t = 600 $$ 부터는 원본의 위치를 사실상 잊은 것입니다. 섞은 노이즈가 원본의 정보를 덮어 버렸기 때문입니다. $$ t $$ 를 줄이면 위치는 조금 더 남지만, DDIM에서는 목표 차선에 도착하지 못하는 점이 늘어납니다. 표에서 가장 작은 $$ t = 100 $$ 에서도 위치가 0.3 정도 바뀝니다.
- **DDIM inversion은 끝까지 되돌릴수록 오히려 좋아집니다.** 노이즈를 새로 뽑지 않으므로 $$ \mathbf{x}_T $$ 까지 가도 원본의 정보가 사라지지 않습니다. 겉보기에는 노이즈지만 "이 점의 위치" 가 그 값에 담겨 있습니다. 조건을 바꾸지 않고 그대로 되돌리면 원본과의 거리가 평균 0.003으로 거의 완전히 복원됩니다. 중간에서 멈추면 오차가 더 큰데, 1번 차선의 흔적이 남은 채로 조건이 바뀌기 때문으로 보입니다.
- 매 step 새 노이즈를 더하는 DDPM은 이런 역방향 추적이 불가능합니다. 같은 $$ \mathbf{x}_t $$ 에서 두 번 되돌리면 서로 다른 점에 도착하기 때문입니다. 다만 2차원에서 매우 깨끗하게 나온 결과이고, 실제 이미지에서는 CFG를 함께 쓸 때 inversion의 오차가 커지는 등 추가로 다룰 문제가 있습니다.

<br>

## **12. 예제 1 : 노이즈 → 전방 카메라 영상**

<br>

- 첫 예제는 가장 기본적인 diffusion입니다. 2D 노이즈에서 출발해 **전방 카메라 영상과 같은 분포의 새 영상**을 만듭니다. 캘리브레이션도, 깊이도 쓰지 않고 영상만 사용합니다. 1장의 구분으로는 prior $$ p(\mathbf{x}) $$ 를 배우는 예제입니다.
- 이 예제에서 정한 데이터 분할, 평가 지표, 통과 기준을 정하는 방식은 뒤의 예제에서도 같은 틀로 사용합니다.

<br>

### **12.1. 데이터와 분할**

<br>

- [Cityscapes](https://www.cityscapes-dataset.com/)의 전방 카메라 영상(`leftImg8bit`) 약 25,000장을 $$ 64 \times 128 $$ 로 줄여서 사용합니다. 해상도가 낮은 대신 GPU 한 장에서 하루 안에 학습과 평가를 마칠 수 있습니다.
- 학습, 검증, 테스트는 **도시가 겹치지 않게** 나눕니다. 같은 도시의 영상은 건물 양식, 도로 색, 날씨가 비슷해서 도시가 섞이면 생성 결과가 테스트 영상과 실제보다 비슷해 보입니다.

<br>

| 분할 | 출처 | 장수 | 용도 |
| --- | --- | --- | --- |
| 학습 | 공식 `train` + `train_extra` | 22,973 | 학습 |
| 검증 | 공식 `test` 분할 중 500장 | 500 | 학습 중 어느 시점의 가중치를 쓸 지 고르는 데에만 사용 |
| 테스트 | 공식 `val` 분할 (frankfurt, lindau, munster) | 500 | 최종 수치 보고에만 사용 |

<br>

### **12.2. 생성 결과를 어떻게 평가하는가**

<br>

- 생성 모델에는 "정답 영상" 이 없습니다. 노이즈 하나에 대응하는 정답이 없기 때문에 픽셀 오차로 평가할 수 없고, **생성한 영상들의 분포**가 **실제 영상들의 분포**와 같은 지를 봐야 합니다. 이 글에서는 네 가지를 측정합니다.

<br>

- **(1) KID (Kernel Inception Distance)** : 두 영상 집합을 사전 학습된 분류 네트워크의 특징 공간으로 옮긴 뒤, 두 특징 분포의 거리를 `MMD (Maximum Mean Discrepancy)` 로 잽니다. 특징은 ImageNet으로 학습한 ResNet18의 마지막 pooling 출력(512차원)이고, 커널은 $$ k(\mathbf{a}, \mathbf{b}) = (\mathbf{a}^{\top}\mathbf{b} / d + 1)^3 $$ 입니다. 생성 특징 $$ \{\mathbf{a}_i\}_{i=1}^{m} $$ 과 실제 특징 $$ \{\mathbf{b}_j\}_{j=1}^{m} $$ 에 대해,

<br>

- $$ \begin{aligned} \mathrm{KID} & = \frac{1}{m(m-1)} \sum_{i \neq i^{\prime}} k(\mathbf{a}_i, \mathbf{a}_{i^{\prime}}) + \frac{1}{m(m-1)} \sum_{j \neq j^{\prime}} k(\mathbf{b}_j, \mathbf{b}_{j^{\prime}}) \\ & \quad - \frac{2}{m^2} \sum_{i, j} k(\mathbf{a}_i, \mathbf{b}_j) \end{aligned} \tag{12.1} $$

<br>

- 두 분포가 같으면 기댓값이 0이고, 다를수록 커집니다. 첫 두 항에서 자기 자신과의 커널 값($$ i = i' $$)을 빼기 때문에 추정치가 편향되지 않으며, 그래서 표본이 500장 정도로 적을 때 `FID` 보다 믿을 만합니다. 100장씩 100번 뽑아 계산한 평균과 표준편차를 보고합니다.
- KID는 절대값보다 **비교 기준**이 중요합니다. 그래서 같은 방식으로 **실제 검증 영상과 실제 테스트 영상 사이의 KID**를 함께 계산해 둡니다. 서로 다른 도시의 진짜 영상끼리도 0이 아닌 값이 나오므로, 생성 결과가 이 값에 얼마나 가까운 지를 봅니다.

<br>

- **(2) 밝기 / 디테일이 실제 범위 안에 있는 비율** : 영상마다 평균 밝기와 디테일(회색조 영상에 Laplacian을 적용한 절대값의 평균)을 계산하고, 학습 영상의 5~95% 구간 안에 들어오는 생성 영상의 비율을 봅니다. KID 하나로는 "모두 너무 밝다" 나 "모두 뭉개졌다" 같은 실패를 알아보기 어려워서 따로 확인합니다.
- **(3) 복사율** : 생성 영상마다 특징 공간에서 가장 가까운 학습 영상을 찾고, 그 거리가 "검증 영상이 학습 영상과 가장 가까운 거리"의 하위 5%보다 가까우면 복사로 봅니다. 모델이 학습 영상을 외워서 그대로 내놓는 지 확인하기 위함입니다.
- **(4) 눈으로 보기** : 샘플은 **고정된 seed의 앞에서부터** 보여 줍니다. 잘 나온 것을 골라서 보여 주면 수치와 그림이 서로 다른 이야기를 하게 되기 때문입니다.

<br>

- 통과 기준은 **학습을 시작하기 전에 정해서 로그에 기록**하고, 결과를 본 뒤에는 바꾸지 않습니다. 결과를 보고 기준을 바꾸면 어떤 결과든 통과로 만들 수 있기 때문입니다.

<br>

| 기준 | 값 |
| --- | --- |
| KID (테스트 500장) | $$ \leq 0.10 $$ |
| 밝기 범위 안 비율 | $$ \geq 0.8 $$ |
| 디테일 범위 안 비율 | $$ \geq 0.8 $$ |
| 복사율 | $$ \leq 0.15 $$ |

<br>

### **12.3. 학습 설정**

<br>

- 9.4절의 U-Net(17.2M)을 60,000 iteration, batch 128로 학습하고, 좌우 반전만 augmentation으로 씁니다. 5,000 iteration마다 EMA 가중치로 검증 KID를 계산하고, 가장 낮은 시점의 EMA 가중치를 최종 모델로 씁니다.
- 8.5절의 두 설정을 같은 조건에서 학습합니다.
    - `v_cos` : v-prediction + cosine schedule
    - `eps_lin` : ε-prediction + linear schedule (DDPM 논문의 원래 설정)
- 학습이 끝나면 같은 모델로 DDPM 1000 step과 DDIM 100, 50, 20, 10 step 샘플링을 모두 평가합니다.

<br>

### **12.4. 결과**

<br>

- 먼저 생성 결과입니다. 윗부분은 실제 테스트 영상, 아랫부분은 `v_cos` 의 DDPM 1000 step 생성 결과로 고정 seed의 앞 16장입니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex1/ex1_samples.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 학습 데이터에 없는 새로운 장면이 만들어지고, 도로, 주차된 차, 건물, 하늘의 배치가 실제 Cityscapes 영상과 비슷합니다. 아래쪽에 보이는 자차의 보닛과 엠블럼처럼 데이터셋에 늘 등장하는 특징까지 학습했습니다.
- 다음은 실제 12장과 생성 12장을 섞은 그림입니다. 어느 것이 생성인 지 맞혀 보시기 바랍니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex1/ex1_quiz.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 정답은 아래 그림입니다(G = 생성, R = 실제). 3, 5, 6, 7, 8, 11, 12, 13, 19, 20, 22, 24번이 생성입니다. 정답률을 측정한 실험은 아니지만, 필자도 $$ 64 \times 128 $$ 해상도에서는 구분하기 어려웠습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex1/ex1_quiz_answer.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 수치는 다음과 같습니다(테스트 500장, 통과 기준을 모두 만족하면 **굵게** 표시).

<br>

| 설정 | 샘플러 | KID | 밝기 | 디테일 | 복사율 | 장당 시간 |
| --- | --- | --- | --- | --- | --- | --- |
| `v_cos` | DDPM 1000 | **0.080 ± 0.015** | 0.92 | 0.87 | 0.09 | 0.37 s |
| `v_cos` | DDIM 100 | 0.107 | 0.94 | 0.81 | 0.04 | 0.038 s |
| `v_cos` | DDIM 50 | 0.134 | 0.96 | 0.74 | 0.03 | 0.019 s |
| `v_cos` | DDIM 20 | 0.205 | 0.98 | 0.47 | 0.01 | 0.008 s |
| `v_cos` | DDIM 10 | 0.305 | 0.99 | 0.08 | 0.00 | 0.004 s |
| `eps_lin` | DDPM 1000 | **0.079 ± 0.015** | 0.81 | 0.85 | 0.06 | 0.37 s |
| `eps_lin` | DDIM 100 | 0.206 | 0.69 | 0.39 | 0.01 | 0.038 s |
| `eps_lin` | DDIM 50 | 0.309 | 0.69 | 0.39 | 0.01 | 0.019 s |
| `eps_lin` | DDIM 20 | 0.568 | 0.68 | 0.47 | 0.00 | 0.008 s |
| `eps_lin` | DDIM 10 | 0.965 | 0.67 | 0.46 | 0.00 | 0.004 s |
| 참고 : 실제 검증 vs 실제 테스트 | - | 0.020 ± 0.008 | 0.70 | 0.80 | 0.03 | - |

<br>

- 두 설정 모두 **DDPM 1000 step에서만 통과**했습니다. 이 해상도에서 DDPM 1000 step의 품질은 두 설정이 같습니다.
- 차이는 step을 줄일 때 나타납니다. DDIM에서는 모든 step 수에서 `v_cos` 의 KID가 2~3배 낮습니다. `eps_lin` 은 DDIM으로 가면 밝기 범위 안 비율이 0.67~0.69로 무너지는데, 영상이 전체적으로 어두워지거나 밝아지는 실패입니다. `v_cos` 는 밝기는 유지하지만 step이 10까지 줄면 디테일이 0.08로 떨어집니다. 영상이 뭉개진다는 뜻입니다.
- 참고 행의 밝기 0.70은 실제 테스트 영상도 30%는 학습 영상의 밝기 범위를 벗어난다는 뜻입니다. 테스트 도시의 날씨와 조명이 학습 도시와 다르기 때문이며, 이 값이 생성 모델이 넘을 수 없는 상한은 아닙니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex1/ex1_steps_metrics.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 같은 시작 노이즈 $$ \mathbf{x}_T $$ 에서 샘플러만 바꾼 결과입니다. DDIM($$ \eta = 0 $$)은 결정론적이므로 step 수가 달라도 **같은 장면**이 나오고, step이 줄수록 뭉개집니다. 서로 다른 두 모델(`v_cos`, `eps_lin`)이 같은 노이즈에서 비슷한 장면을 만드는 것도 흥미로운 점입니다. 노이즈에서 장면으로 가는 대응이 학습 데이터에 의해 상당 부분 정해진다는 뜻입니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex1/ex1_steps_grid.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 생성 과정을 들여다보겠습니다. 윗줄은 각 step의 $$ \mathbf{x}_t $$, 아랫줄은 그 순간 모델이 추정한 $$ \hat{\mathbf{x}}_0 $$ (식 (8.9)) 입니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex1/ex1_reverse.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- $$ t = 1000 $$ 의 $$ \hat{\mathbf{x}}_0 $$ 는 데이터셋의 **평균적인 장면**(흐린 도로와 하늘)입니다. 아무 정보가 없을 때 L2 기준의 최선은 평균이기 때문입니다(1.3절의 식 (1.2)와 같은 이유). 이후 도로와 건물의 큰 배치 → 차 같은 물체 → 세부 순서로 정해집니다. 6.3절에서 본 "세부가 먼저 사라지고 큰 구도가 나중에 사라진다" 의 정확히 반대 순서입니다.

<br>

- 학습 곡선입니다. v와 ε의 loss는 맞히는 대상이 달라서 크기를 서로 비교할 수 없으므로 오른쪽의 검증 KID를 봅니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex1/ex1_training.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- `v_cos` 는 1만~1.5만 iteration에서 거의 수렴하고, `eps_lin` 은 6만 iteration까지 계속 좋아지고 있습니다. 단, 이 검증 KID는 DDIM 50 step으로 계산했기 때문에 DDIM에 약한 `eps_lin` 에 불리한 비교입니다.
- 마지막으로 모델이 학습 영상을 외웠는 지 확인합니다. 윗줄은 생성 영상, 아랫줄은 특징 공간에서 가장 가까운 학습 영상입니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex1/ex1_nearest.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 모두 다른 장면이고, 복사 판정 거리보다 가까운 것은 없습니다. 아래는 밝기, 디테일, 최근접 거리의 분포를 실제 영상과 비교한 것이며, 생성 분포가 실제와 겹칩니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex1/ex1_hist.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 예제 1에서 확인한 것을 정리하면 다음과 같습니다.
    - 약 2.3만 장의 영상으로 **학습에 없던, 그럴 듯한 도로 영상**을 생성할 수 있습니다(KID 0.080, 기준 0.10).
    - DDPM 1000 step에서는 `v_cos` 와 `eps_lin` 의 품질이 같고, step을 줄이면 `v_cos` 가 훨씬 덜 망가집니다. 원인을 v와 cosine 중 하나로 나눌 수는 없습니다.
    - 해상도가 $$ 64 \times 128 $$ 이라는 조건에서의 결과입니다.

<br>

## **13. 예제 2 : 노이즈 → IPM BEV 영상**

<br>

- 두 번째 예제는 생성 대상을 [IPM](https://gaussian37.io/vision-concept-ipm/)으로 만든 `BEV` 영상으로 바꿉니다. 영상마다 **자기 카메라의 캘리브레이션**으로 지면($$ Z = 0 $$) 평면에 투영하므로, 데이터에 카메라 기하가 들어갑니다. 여전히 prior를 배우는 예제이고, 모델 구조와 학습 방법은 예제 1과 같습니다.

<br>

### **13.1. 데이터**

<br>

- 범위는 전방 $$ X = 8 \sim 40 $$ m, 좌우 $$ Y = -8 \sim +8 $$ m, 간격 0.25 m 이므로 BEV는 $$ 128 \times 64 $$ 입니다(그림의 위쪽이 먼 곳). 분할은 예제 1과 같습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex2/ex2_data.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- IPM은 모든 픽셀이 지면 위에 있다고 가정하므로, 차선처럼 실제로 지면에 있는 것은 평행하게 펴지고, 지면이 아닌 차와 건물은 카메라에서 멀어지는 방향으로 길게 늘어납니다. 아래쪽의 검은 쐐기는 카메라 화각 밖이라 값이 없는 영역입니다.
- 예제 1의 기준에 한 가지를 더합니다. **화각 밖이어야 하는 칸이 검은색인 비율**입니다. 생성 모델이 카메라 기하가 만든 구조를 지키는 지 보기 위함입니다. 밝기와 디테일은 BEV에서 항상 보이는 영역만으로 계산합니다.

<br>

| 기준 | 값 |
| --- | --- |
| KID (테스트 500장) | $$ \leq 0.117 $$ (실제 검증 vs 실제 테스트 KID 0.039의 3배) |
| 밝기 / 디테일 범위 안 비율 | 각각 $$ \geq 0.8 $$ |
| 복사율 | $$ \leq 0.15 $$ |
| 화각 밖 검정 비율 | $$ \geq 0.95 $$ |

<br>

- 학습은 100,000 iteration이고, 검증 KID(DDPM 250 step)가 가장 낮은 EMA 시점을 썼습니다(`v_cos` 75,000, `eps_lin` 85,000).

<br>

### **13.2. 결과**

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex2/ex2_samples.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 위가 실제 테스트 BEV, 아래가 `v_cos` DDPM 1000 step의 고정 seed 앞 24장입니다. 평행한 차선, 길게 늘어난 건물과 차, 그림자까지 IPM 특유의 모습이 생성됩니다. 다만 이것은 **실제로 위에서 본 영상이 아니라 "IPM처럼 보이는 영상"** 입니다. 늘어난 물체까지 데이터의 특징으로 학습했기 때문입니다.

<br>

| 설정 | 샘플러 | KID | 밝기 | 디테일 | 복사율 | 화각 | 장당 시간 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v_cos` | DDPM 1000 | **0.095 ± 0.014** | 0.91 | 0.86 | 0.09 | 1.00 | 0.370 s |
| `v_cos` | DDIM 100 | 0.144 | 0.95 | 0.82 | 0.10 | 1.00 | 0.037 s |
| `v_cos` | DDIM 50 | 0.204 | 0.97 | 0.75 | 0.09 | 1.00 | 0.019 s |
| `v_cos` | DDIM 20 | 0.389 | 0.99 | 0.55 | 0.14 | 1.00 | 0.008 s |
| `v_cos` | DDIM 10 | 0.678 | 1.00 | 0.22 | 0.24 | 1.00 | 0.004 s |
| `eps_lin` | DDPM 1000 | 0.140 ± 0.015 | 0.86 | 0.83 | 0.09 | 1.00 | 0.369 s |
| `eps_lin` | DDIM 100 | 0.423 | 0.75 | 0.65 | 0.01 | 0.99 | 0.037 s |
| `eps_lin` | DDIM 50 | 0.512 | 0.74 | 0.72 | 0.01 | 0.99 | 0.019 s |
| `eps_lin` | DDIM 20 | 0.705 | 0.74 | 0.72 | 0.01 | 0.99 | 0.008 s |
| `eps_lin` | DDIM 10 | 0.962 | 0.74 | 0.67 | 0.00 | 0.98 | 0.004 s |
| 참고 : 실제 검증 vs 실제 테스트 | - | 0.039 ± 0.008 | 0.81 | 0.81 | 0.02 | 1.00 | - |

<br>

- 이번에는 **`v_cos` + DDPM 1000 step만 통과**했습니다. 예제 1에서는 같았던 DDPM 1000 step의 품질도 `eps_lin` 이 KID 0.140으로 기준에 못 미쳤습니다.
- `v_cos` 의 0.095는 기준 0.117보다 부분집합 간 표준편차(0.014)의 약 1.6배 아래입니다. 통과이지만 여유가 크지는 않습니다.
- 모든 설정에서 화각 비율이 0.98 이상입니다. 캘리브레이션이 만든 기하 구조(화각 밖 검은 쐐기)는 노이즈에서 출발해도 그대로 재현됩니다.
- `eps_lin` 은 DDIM에서 밝기가 무너지는 예제 1의 증상이 그대로 나타나고, `v_cos` 에서는 나타나지 않습니다.
- `v_cos` DDIM 10의 복사율 0.24는 뭉개진 평균적인 BEV가 특징 공간에서 흔한 학습 BEV와 가깝게 잡힌 것입니다. 아래 최근접 그림에서 보듯 같은 장면을 복사한 것은 아닙니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex2/ex2_steps_metrics.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex2/ex2_reverse.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 생성 과정에서도 BEV다운 순서가 보입니다. $$ t = 1000 $$ 의 $$ \hat{\mathbf{x}}_0 $$ 는 화각 쐐기 모양의 평균 BEV이고, **기하 구조 → 건물 그림자 → 차선** 순서로 정해집니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex2/ex2_nearest.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 최근접 학습 BEV와의 비교에서 한 장이 기준선(0.032) 바로 아래(0.031)에 걸렸습니다. 앞차가 있는 직선 도로라는 흔한 구도가 비슷할 뿐, 같은 장면은 아닙니다.
- 예제 1과 같은 형식의 퀴즈도 남겨 둡니다(배치는 예제 1과 다릅니다).

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex2/ex2_quiz.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 정답은 1, 3, 8, 9, 10, 11, 15, 16, 17, 19, 20, 24번이 생성입니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex2/ex2_quiz_answer.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 예제 2에서 확인한 것은 다음과 같습니다.
    - 카메라 기하가 들어간 표현(IPM BEV)도 같은 방법으로 생성할 수 있고, 화각 같은 기하 구조는 거의 완벽하게 지켜집니다.
    - 이번에는 DDPM 1000 step에서도 `v_cos` 만 기준을 넘었습니다. 예제 1과 마찬가지로 원인을 v와 cosine 중 하나로 나눌 수는 없습니다.

<br>

## **14. 예제 3 : 3D 노이즈 → 3D 컬러 볼륨**

<br>

- 세 번째 예제는 생성 대상을 **3D**로 바꿉니다. 이 시리즈의 목표인 "카메라 → 3D 장면" 으로 가기 전에, 조건 없이 3D 장면의 분포를 배울 수 있는 지부터 확인합니다.

<br>

### **14.1. 3D 데이터 만들기**

<br>

- Cityscapes는 스테레오 카메라의 `disparity` 를 함께 제공합니다. disparity와 캘리브레이션으로 픽셀마다 3D 점을 만들고, 영상마다 지면 평면을 맞춰서 높이를 **지면으로부터의 높이**로 바꾼 뒤(지면 근처 ±0.15 m는 높이 0), 아래 격자에 모아 voxel을 만듭니다. voxel마다 **점유 여부와 평균 색**을 가집니다.

<br>

| 축 | 범위 | 간격 | 칸 수 |
| --- | --- | --- | --- |
| 높이 $$ Z $$ | $$ -0.3 \sim 2.0 $$ m | 0.1 m | 24 |
| 전방 $$ X $$ | $$ 8 \sim 30 $$ m | 0.25 m | 88 |
| 좌우 $$ Y $$ | $$ -8 \sim +8 $$ m | 0.25 m | 64 |

<br>

- 카메라에서 보이지 않는 곳(가려진 곳, 화각 밖)은 비어 있는 것으로 둡니다. 따라서 이 모델이 배우는 것은 정확히는 "**전방 스테레오 카메라 한 대에 보이는 3D**" 입니다. 학습 볼륨에서 점유된 voxel은 전체의 약 3.3%입니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex3/ex3_data.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 왼쪽부터 원본 영상, 볼륨을 차량 카메라 위치에서 렌더링한 영상(`front render`), 3D 볼륨입니다.
- 네트워크는 예제 1, 2와 같은 2D U-Net을 씁니다. **높이 축을 채널로 접어서** (점유 24 + R 24 + G 24 + B 24) = 96채널 × $$ 88 \times 64 $$ 의 2D 텐서로 넣습니다. 점유는 $$ \pm 1 $$, 색은 $$ [-1, 1] $$ 이고 빈 칸의 색은 0입니다. 3D convolution을 쓰지 않아도 되므로 구현이 그대로이고, 높이 방향의 관계는 채널을 섞는 convolution이 배웁니다. 기본 채널을 96으로 넓혀서 파라미터는 약 38.9M입니다.

<br>

### **14.2. 3D를 어떻게 평가하는가**

<br>

- 3D 볼륨끼리의 분포 거리를 바로 재는 좋은 지표가 없으므로, 3D를 **두 가지 2D 영상으로 렌더링**해서 예제 1과 같은 KID로 비교합니다.
    - `front render` : 차량 카메라 위치(지면에서 1.22 m)에서 본 영상. 물체의 모양과 색을 봅니다.
    - `top render` : 위에서 본 영상(각 기둥의 가장 높은 voxel의 색). 도로 배치와 차선을 봅니다.
- 여기에 3D 구조를 직접 보는 지표 세 가지를 더합니다.
    - **높이 분포 L1** : 점유된 voxel이 높이별로 얼마나 있는 지의 분포를, 실제 테스트 볼륨의 분포와 비교한 L1 거리
    - **밀도 비** : 점유된 voxel 비율이 실제의 몇 배인가
    - **복사율** : `top render` 특징으로 계산(예제 1과 같은 방식)

<br>

| 기준 | 값 | 참고 : 실제 검증 vs 실제 테스트 |
| --- | --- | --- |
| KID front | $$ \leq 0.10 $$ | 0.009 |
| KID top | $$ \leq 0.10 $$ | 0.030 |
| 높이 분포 L1 | $$ \leq 0.158 $$ (실제끼리 값의 3배) | 0.053 |
| 밀도 비 | $$ 0.7 \sim 1.3 $$ | 0.99 |
| 복사율 | $$ \leq 0.15 $$ | 0.034 |

<br>

- 처음에는 80,000 iteration으로 학습했지만 검증 KID가 계속 내려가고 있어서, 같은 기준으로 200,000 iteration까지 이어서 학습했습니다. 기준은 바꾸지 않았습니다. 설정은 `v_cos` 하나입니다(예제 1, 2에서 `eps_lin` 이 DDIM에 약했기 때문).

<br>

### **14.3. 결과 : 기준 미달**

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex3/ex3_training.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 검증 KID(front render)는 약 14만 iteration 이후 0.11~0.12 근처에서 거의 내려가지 않습니다. 가장 낮은 190,000 iteration의 EMA 가중치를 사용했습니다.

<br>

| 샘플러 | KID front | KID top | 높이 L1 | 밀도 비 | 복사율 | 판정 |
| --- | --- | --- | --- | --- | --- | --- |
| DDPM 1000 | 0.137 ± 0.013 | 0.145 ± 0.021 | **0.046** | **0.99** | **0.008** | 미달 |
| DDIM 100 | 0.144 | 0.197 | 0.063 | 0.99 | 0.004 | 미달 |
| DDIM 50 | 0.135 | 0.188 | 0.110 | 0.97 | 0.006 | 미달 |
| DDIM 20 | 0.151 | 0.211 | 0.264 | 0.92 | 0.010 | 미달 |
| DDIM 10 | 0.267 | 0.368 | 0.507 | 0.84 | 0.012 | 미달 |

<br>

- **두 KID가 모두 기준 0.10을 넘어서 통과하지 못했습니다.** 반면 3D 구조를 직접 보는 세 지표는 모두 기준 안이고, 특히 높이 분포 L1 0.046은 실제 영상끼리의 값 0.053보다도 작습니다.
- 그림으로 보면 이 차이가 이해됩니다. 아래는 실제 테스트 볼륨이고, 그 아래가 생성 볼륨입니다(고정 seed 앞 8개). 줄마다 front render, top render, 높이 지도, 3D입니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex3/ex3_real.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex3/ex3_samples.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 생성 볼륨은 **배치**를 잘 배웠습니다. 앞으로 뻗은 도로, 양쪽 길가의 물체, 화각 쐐기, 먼 곳일수록 듬성듬성해지는 점유가 모두 실제와 비슷합니다.
- 하지만 **겉모습**은 실제와 다릅니다. 실제 볼륨의 빨간 차, 흰 차, 횡단보도 같은 또렷한 색과 무늬 대신, 생성 볼륨의 물체는 대부분 회색 덩어리이고 top render의 차선도 흐립니다. KID가 보는 것이 바로 이 겉모습입니다.
- 아래 높이 분포를 보면 DDPM 1000 step의 분포가 실제와 거의 겹칩니다. DDIM 10 step은 0.3 m 이상의 voxel이 크게 줄어드는데, step을 줄이면 물체부터 사라진다는 뜻입니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex3/ex3_height.png" alt="Drawing" style="width: 600px;"/></center>
<br>

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex3/ex3_steps.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex3/ex3_reverse.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 생성 과정의 $$ \hat{\mathbf{x}}_0 $$ 를 front render로 보면, 2D 예제와 마찬가지로 평균적인 도로 판이 먼저 나오고 그 위에 물체가 올라옵니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex3/ex3_nearest.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 최근접 학습 볼륨 비교에서는 12개 중 한 개(0.027)가 복사 판정 거리 0.030 아래에 걸렸지만, top render를 보면 직선 도로라는 구도가 비슷할 뿐 같은 장면은 아닙니다. 전체 500개 기준 복사율은 0.008입니다.

<br>

- 아래 뷰어에서 실제 볼륨과 생성 볼륨을 직접 돌려 볼 수 있습니다. 마우스 왼쪽 버튼으로 회전, 휠로 확대, 오른쪽 버튼으로 이동합니다. 생성 볼륨은 위 그림과 같은 고정 seed의 앞 8개입니다.

<br>
<center><iframe src="../assets/img/dl/concept/diffusion/viewer/ex3_viewer.html" width="100%" height="520" style="border:0;" loading="lazy"></iframe></center>
<br>

- [뷰어를 새 창에서 열기](../assets/img/dl/concept/diffusion/viewer/ex3_viewer.html)

<br>

### **14.4. 예제 3을 어떻게 볼 것인가**

<br>

- 예제 3은 미리 정한 기준을 통과하지 못했으므로 "3D 장면을 잘 생성한다" 고 말할 수 없습니다. 이 글에서는 **한계 사례**로 남겨 둡니다. 측정으로 확인된 것과 확인되지 않은 것을 나누면 다음과 같습니다.
    - **확인된 것** : 3D의 통계적 구조(높이별 분포, 점유 밀도, 도로와 길가 물체의 배치)는 실제와 구분되지 않는 수준으로 배웠습니다. 학습 볼륨을 복사하지도 않았습니다.
    - **확인된 것** : 물체의 색과 무늬, 차선 같은 겉모습은 기준에 못 미쳤고, 학습을 2.5배 늘려도 14만 iteration 이후로는 거의 개선되지 않았습니다.
    - **확인되지 않은 것** : 무엇 때문인지는 이 실험만으로 가를 수 없습니다. 후보는 높이를 채널로 접는 표현(같은 위치의 색 72채널을 한 번에 다룸), 3.3%뿐인 점유 voxel에 비해 대부분이 빈 칸인 데이터, 모델 크기와 학습량입니다.
- 한 가지 생각해 볼 점이 있습니다. 조건 없이 3D 장면을 처음부터 상상하는 것은, 카메라 영상을 보고 3D를 그리는 것보다 훨씬 어려운 문제입니다. 1.4절의 ③에서 말했듯이, 조건부 생성에서는 관측이 겉모습의 대부분을 알려 주고 prior는 관측이 없는 빈칸만 채우면 됩니다. 2편의 예제 5에서는 이 모델에 **카메라 영상을 조건으로** 주었을 때 무엇이 바뀌는 지 확인합니다.

<br>

## **15. 정리**

<br>

- 이론의 흐름을 한 줄씩 정리하면 다음과 같습니다.
    - **prior와 posterior** : 실제로 쓰는 것은 관측이 주어진 posterior $$ p(\mathbf{x} \mid \mathbf{c}) $$ 이지만, 노이즈에서 출발한다는 것과 빈칸을 prior가 채운다는 것은 조건이 있어도 그대로이므로 prior부터 공부한다.
    - **MLE** : loss는 가정한 분포의 NLL이고, 모델은 분포를 추정한다.
    - **VAE** : $$ \log p_\theta(\mathbf{x}) $$ 를 직접 키울 수 없으므로 ELBO를 키운다. 노이즈에서 영상까지 한 번에 간다.
    - **DDPM** : VAE의 latent를 $$ \mathbf{x}_{1:T} $$ 로 바꾸고 encoder를 고정된 노이즈 추가 과정으로 둔다. ELBO는 결국 $$ \lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \rVert^2 $$ 가 된다. 조금씩 여러 번 간다.
    - **cosine schedule, v-prediction** : 노이즈를 섞는 속도와 예측 대상을 바꾼 것이며, 같은 모델을 $$ t $$ 별 가중치만 다르게 학습하는 것으로 볼 수 있다.
    - **DDIM** : 학습은 marginal만 사용했으므로, 같은 모델로 결정론적이면서 step을 건너뛰는 샘플링이 가능하다.

<br>

- 예제 결과는 다음과 같습니다. 모든 기준은 학습 전에 정했고, 수치는 도시가 겹치지 않는 테스트 500장에서 계산했습니다.

<br>

| 예제 | 생성 대상 | 판정 | 핵심 수치 |
| --- | --- | --- | --- |
| 예제 1 | 전방 카메라 영상 $$ 64 \times 128 $$ | 통과 (`v_cos`, `eps_lin` 모두 DDPM 1000) | KID 0.080 / 0.079 (기준 0.10) |
| 예제 2 | IPM BEV $$ 128 \times 64 $$ | `v_cos` 통과, `eps_lin` 미달 | KID 0.095 / 0.140 (기준 0.117) |
| 예제 3 | 3D 컬러 볼륨 $$ 24 \times 88 \times 64 $$ | 미달 (한계 사례) | KID front 0.137, top 0.145 (기준 0.10). 높이 분포, 밀도, 복사율은 기준 안 |

<br>

- 세 예제를 지나면서 확인한 것은 다음과 같습니다.
    - 같은 diffusion 방법이 영상, 카메라 기하가 들어간 BEV, 3D 볼륨에 그대로 적용됩니다. 바뀌는 것은 데이터를 텐서로 만드는 방법과 평가 방법입니다.
    - step을 줄이는 DDIM은 품질을 잃으며, 얼마나 잃는 지는 예측 대상과 schedule의 선택에 크게 좌우됩니다.
    - 조건이 없는 3D 생성에서는 배치는 배웠지만 겉모습은 기준에 못 미쳤습니다.
- [2편](https://gaussian37.io/dl-concept-diffusion2/)에서는 조건을 넣는 방법과 `classifier-free guidance` 를 다루고, segmentation → 영상(예제 4), 카메라 영상 → 3D(예제 5)로 posterior를 학습합니다.

<br>

## **16. 부록 : 헷갈리기 쉬운 표기와 사실 관계**

<br>

- diffusion 관련 자료를 여러 개 함께 볼 때 기호나 설명 방식이 달라 헷갈리기 쉬운 부분을 정리합니다.

<br>

| 항목 | 자주 보이는 다른 표기·설명 | 이 글 | 이유 |
| --- | --- | --- | --- |
| 정규 분포 | $$ N(\mathbf{x} \mid \boldsymbol{\mu}, \sigma^2) $$ | $$ \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, \sigma^2\mathbf{I}) $$ | DDPM 논문 표기, 조건부 확률의 세로선과 구분 |
| 7~8장 전개 단위 | 픽셀 하나(스칼라 $$ x_t $$)로 전개 후 일반화 | 벡터 $$ \mathbf{x}_t $$ 로 바로 전개 | 공분산이 $$ \mathbf{I} $$ 의 상수배라 결과가 같음 |
| reverse 분산 | $$ \sigma_\theta^2 $$ | $$ \sigma_t^2 $$ | 학습하지 않는 값이므로 $$ \theta $$ 를 붙이지 않음 |
| DDIM의 분산 | $$ \beta_{\tau_i} = 1 - \bar{\alpha}_{\tau_i}/\bar{\alpha}_{\tau_{i-1}} $$ 를 새로 정의해서 사용 | $$ \bar{\alpha} $$ 만으로 식 (10.3) 작성 | 기존 $$ \beta_t $$ 와 같은 글자가 다른 값을 뜻하는 충돌 방지 |
| DDIM의 $$ \bar{\alpha} $$ | DDIM 논문은 $$ \bar{\alpha}_t $$ 를 $$ \alpha_t $$ 로 씀 | DDPM과 같은 $$ \bar{\alpha}_t $$ | 한 글 안에서 같은 기호 유지 |
| 학습 시 $$ t $$ 범위 | 유도는 $$ \{2, \ldots, T\} $$, 알고리즘은 $$ \{1, \ldots, T\} $$ | $$ L_0 $$ 도 같은 형태로 근사하여 $$ \{1, \ldots, T\} $$ 라고 명시 | DDPM 논문과 동일 |
| v의 부호 | $$ \mathbf{v} = \sqrt{\bar{\alpha}_t}\boldsymbol{\epsilon} - \sqrt{1 - \bar{\alpha}_t}\mathbf{x}_0 $$ 외에 반대 부호를 쓰는 구현도 있음 | 식 (8.8) | 부호가 반대여도 식 (8.9)의 변환 부호만 바뀌고 학습 결과는 같음 |

<br>

[deep learning 관련 글 목록](https://gaussian37.io/dl-concept-table/)

<br>

<script>
/* 절 링크로 들어왔을 때, 수식과 그림이 그려지며 밀리는 만큼 위치를 다시 맞춤. 직접 스크롤하면 멈춤 */
(function () {
  var target = null, limit = 0;
  function start() {
    var id = '';
    try { id = decodeURIComponent(location.hash.slice(1)); } catch (e) {}
    target = id ? document.getElementById(id) : null;
    limit = Date.now() + 90000;
    keep();
  }
  function keep() {
    if (!target) return;
    if (Date.now() > limit) { target = null; return; }
    var gap = target.getBoundingClientRect().top - 84;
    if (Math.abs(gap) > 4) window.scrollTo({ top: window.pageYOffset + gap, behavior: 'instant' });
  }
  function stop() { target = null; }
  ['wheel', 'touchstart', 'keydown', 'mousedown'].forEach(function (n) { addEventListener(n, stop, { passive: true }); });
  addEventListener('hashchange', start);
  if (window.ResizeObserver) new ResizeObserver(keep).observe(document.body);
  start();
})();
</script>
