---
layout: post
title: Diffusion 모델 (2) 조건부 생성과 classifier-free guidance (segmentation → 영상, 카메라 → 3D)
date: 2026-12-29 00:13:00
img: dl/concept/diffusion/thumbnail_2.png
categories: [dl-concept]
tags: [diffusion, conditional generation, classifier-free guidance, latent diffusion, clip, 3d generation] # add tag
---

<br>

[deep learning 관련 글 목록](https://gaussian37.io/dl-concept-table/)

<br>

- 참조 : Diffusion Models Beat GANs on Image Synthesis (classifier guidance) : https://arxiv.org/abs/2105.05233
    - 논문 설명 영상 : Diffusion Models Beat GANs on Image Synthesis : https://youtu.be/mzDqRtJkfRo
- 참조 : Classifier-Free Diffusion Guidance : https://arxiv.org/abs/2207.12598
    - 논문 설명 영상 : Classifier-Free Diffusion Guidance : https://youtu.be/tZYGyjFrt2Y
- 참조 : High-Resolution Image Synthesis with Latent Diffusion Models (LDM) : https://arxiv.org/abs/2112.10752
    - 논문 설명 영상 : High-Resolution Image Synthesis with Latent Diffusion Models : https://youtu.be/VRtTxVCjoqk
- 참조 : Learning Transferable Visual Models From Natural Language Supervision (CLIP) : https://arxiv.org/abs/2103.00020
    - 논문 설명 영상 : Learning Transferable Visual Models From Natural Language Supervision : https://youtu.be/pAV_aXLzFQc
- 참조 : The Cityscapes Dataset for Semantic Urban Scene Understanding : https://arxiv.org/abs/1604.01685
- 예제 그림과 3D 뷰어에 들어 있는 실제 영상, 라벨, 3D 데이터의 출처는 [Cityscapes Dataset](https://www.cityscapes-dataset.com/)이며, 비상업적인 학습 목적으로 줄이거나 변환해서 실었습니다.

<br>

- 사전 지식 : [Diffusion 모델 (1) 원리와 무조건 생성](https://gaussian37.io/dl-concept-diffusion/)
- 사전 지식 : [IPM(Inverse Perspective Mapping)을 이용한 BEV(Bird Eye View) 변환](https://gaussian37.io/vision-concept-ipm/)

<br>

- [1편](https://gaussian37.io/dl-concept-diffusion/)에서는 조건 없이 노이즈에서 영상, BEV, 3D 볼륨을 만드는 prior $$ p(\mathbf{x}) $$ 를 학습했습니다. 이번 글은 이 시리즈의 본론인 **posterior $$ p(\mathbf{x} \mid \mathbf{c}) $$**, 즉 관측 $$ \mathbf{c} $$ 가 주어졌을 때 그 관측과 맞는 장면을 생성하는 방법을 다룹니다.
- 다룰 질문은 세 가지입니다.
    - 조건 $$ \mathbf{c} $$ 를 네트워크에 **어떻게 넣는가**
    - 조건을 **얼마나 강하게 따르게 할 지** 어떻게 조절하는가 (`classifier-free guidance`)
    - 조건부 생성의 결과를 **무엇으로 평가하는가**
- 예제는 두 개입니다. 예제 4는 segmentation map에서 전방 카메라 영상을, 예제 5는 전방 카메라 영상 한 장에서 그 장면의 3D 볼륨을 생성합니다. 1편과 마찬가지로 통과 기준은 학습 전에 정했고, 통과하지 못한 결과도 그대로 싣습니다.
- 수식 번호와 표기는 1편을 따르며, 1편의 식은 "1편 식 (8.9)" 처럼 표시합니다. 링크를 누르면 1편의 해당 절로 이동합니다.

<br>

## **목차**

<br>

- ### 읽기 전에 : 1편에서 가져오는 것
- ### 1. 조건부 diffusion의 학습과 샘플링
- ### 2. 조건을 넣는 세 가지 방법
- ### 3. Classifier-free guidance
- ### 4. Latent Diffusion과 CLIP : Stable Diffusion의 구조
- ### 5. 조건부 생성은 무엇으로 평가하는가
- ### 6. 예제 4 : segmentation map → 전방 카메라 영상
- ### 7. 예제 5 : 전방 카메라 영상 → 3D 컬러 볼륨
- ### 8. 정리

<br>

## **읽기 전에 : 1편에서 가져오는 것**

<br>

- 이 글에서 계속 쓰는 기호와 용어를 모았습니다. 유도 과정은 1편에 있으므로 여기서는 뜻만 적고, 자세한 설명이 있는 절을 함께 적었습니다. 1편을 읽으셨다면 건너뛰어도 됩니다.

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
| score | $$ \nabla_{\mathbf{x}} \log p(\mathbf{x}) $$. 데이터가 더 그럴듯해지는 방향을 가리키는 화살표. 예측한 노이즈의 반대 방향과 같음 | [1편 9.3절](https://gaussian37.io/dl-concept-diffusion/#93-한-step을-가우시안으로-근사할-수-있는-조건) |
| prior, posterior | 관측을 보기 전의 분포 $$ p(\mathbf{x}) $$, 관측 $$ \mathbf{c} $$ 를 본 뒤의 분포 $$ p(\mathbf{x} \mid \mathbf{c}) $$ | [1편 1.1절](https://gaussian37.io/dl-concept-diffusion/#11-두-종류의-생성) |
| regression | 노이즈 없이 정답을 바로 맞히는 보통의 학습. 답이 여러 개이면 그 평균을 냄 | [1편 1.3절](https://gaussian37.io/dl-concept-diffusion/#13-왜-regression이-아니라-생성-모델인가) |
| DDPM, DDIM | 생성하는 방법. DDPM은 매 step 새 노이즈를 더하며 1000번, DDIM은 노이즈를 더하지 않고 건너뛰며 수십 번에 생성 | [1편 9장](https://gaussian37.io/dl-concept-diffusion/#9-ddpm의-샘플링과-가우시안-가정-1), [1편 10장](https://gaussian37.io/dl-concept-diffusion/#10-ddim--같은-모델-다른-샘플링-1) |
| `v_cos` | 1편에서 만든 diffusion 설정의 이름. v를 예측하고 cosine 모양으로 노이즈를 늘림 | [1편 8.5절](https://gaussian37.io/dl-concept-diffusion/#85-noise-schedule과-예측-대상--cosine-schedule-v-prediction) |

<br>

- 예제의 결과표에는 다음 지표가 나옵니다. 계산 방법은 [1편 12.2절](https://gaussian37.io/dl-concept-diffusion/#122-생성-결과를-어떻게-평가하는가)(영상)과 [1편 14.2절](https://gaussian37.io/dl-concept-diffusion/#142-3d를-어떻게-평가하는가)(3D)을 참조하세요.

<br>

| 지표 | 무엇을 재는가 | 좋은 방향 |
| --- | --- | --- |
| KID | 생성 결과 묶음과 실제 데이터 묶음이 얼마나 비슷한가. 영상을 분류 네트워크의 특징으로 바꿔 두 묶음의 분포를 비교 | 낮을수록 |
| mIoU | 생성한 영상을 분할했을 때 정답 라벨과 겹치는 비율(클래스별 평균) | 높을수록 |
| IoU | 생성한 3D와 정답 3D에서 물체가 있는 칸이 겹치는 비율 | 높을수록 |
| Spearman | 두 값의 순서가 얼마나 같은가. 한쪽이 커질 때 다른 쪽도 항상 커지면 1 | 1에 가까울수록 |

<br>

## **1. 조건부 diffusion의 학습과 샘플링**

<br>

- [1편 1.4절](https://gaussian37.io/dl-concept-diffusion/#14-그런데-왜-노이즈에서-시작하는-예제부터-보는가)에서 본 것처럼 조건부 diffusion은 무조건 diffusion에 입력 하나를 더한 것입니다. 데이터가 $$ (\mathbf{x}_0, \mathbf{c}) $$ 쌍으로 주어지고, forward process $$ q(\mathbf{x}_t \mid \mathbf{x}_0) $$ 는 조건과 무관하므로 그대로입니다. [1편 7장](https://gaussian37.io/dl-concept-diffusion/#7-ddpm의-elbo-전개-1)의 전개에서 reverse process의 모든 분포에 $$ \mathbf{c} $$ 를 붙이면 loss는 다음과 같습니다. 예제에서 쓰는 v-prediction으로 적었지만, $$ \mathbf{v} $$ 자리에 $$ \boldsymbol{\epsilon} $$ 을 넣어도 같은 이야기입니다. $$ \mathbf{c} $$ 가 어디에 붙고 어디에 붙지 않는지는 4.2절에서 처음부터 전개합니다.

<br>

- $$ \begin{aligned} L_{\text{cond}} & = \mathbb{E}_{t, \; (\mathbf{x}_0, \mathbf{c}), \; \boldsymbol{\epsilon}} \left[ \left\| \mathbf{v} - \mathbf{v}_\theta \left( \mathbf{x}_t, t, \mathbf{c} \right) \right\|^2 \right] \\ \mathbf{x}_t & = a_t \mathbf{x}_0 + b_t \boldsymbol{\epsilon}, \; \; \mathbf{v} = a_t \boldsymbol{\epsilon} - b_t \mathbf{x}_0 \end{aligned} \tag{1.1} $$

<br>

- 샘플링도 같습니다. $$ \mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 에서 출발해 1편의 DDPM이나 DDIM 샘플러를 그대로 쓰고, 매 step 네트워크에 같은 $$ \mathbf{c} $$ 를 넣을 뿐입니다.
- 같은 $$ \mathbf{c} $$ 로 $$ \mathbf{x}_T $$ 만 바꿔 여러 번 뽑으면 posterior의 서로 다른 표본이 나옵니다. 이 표본들이 **어디에서 서로 다른가**가 곧 관측이 정해 주지 못한 부분이고, 예제 5에서는 이것을 불확실도로 사용합니다.

<br>

- $$ t = T $$ 에서 모델이 추정하는 $$ \hat{\mathbf{x}}_0 $$ 에도 의미가 있습니다. $$ \mathbf{x}_T $$ 는 $$ \mathbf{x}_0 $$ 와 거의 독립이므로, 이 순간 L2 기준의 최선의 답은 $$ \mathbb{E} [\mathbf{x}_0 \mid \mathbf{c}] $$, 즉 **regression의 답([1편 식 (1.2)](https://gaussian37.io/dl-concept-diffusion/#13-왜-regression이-아니라-생성-모델인가))** 입니다. 1편의 예제 1에서는 이 값이 데이터셋 전체의 평균 장면이었고, 조건이 있으면 "이 조건에서의 평균 장면" 이 됩니다. 생성은 이 평균에서 출발해 평균이 뭉개 놓은 부분을 하나의 구체적인 답으로 채워 가는 과정이라고 볼 수 있습니다. 예제 4의 생성 과정 그림에서 이를 확인합니다.

<br>

## **2. 조건을 넣는 세 가지 방법**

<br>

- **(1) Concatenation** : 조건이 생성 대상과 같은 공간 구조를 가지면(segmentation map, depth map, 저해상도 영상 등) 크기를 맞춘 뒤 $$ \mathbf{x}_t $$ 와 채널 방향으로 이어 붙여 U-Net 입력으로 넣습니다. 별도의 조건 encoder가 필요 없고, 같은 위치의 조건과 출력이 자연스럽게 대응됩니다. 예제 4가 이 방식입니다.

<br>

- **(2) Cross-attention** : 조건이 공간 구조가 없는 토큰의 나열(문장, 객체 목록 등)이면 U-Net 중간 feature map $$ \varphi(\mathbf{x}_t) $$ 를 $$ h \times w $$ 개 토큰으로 펼쳐 Query를 만들고, 조건 encoder $$ \tau_\theta $$ 의 출력으로 Key와 Value를 만듭니다. 출력의 각 위치가 "조건의 어느 토큰을 참고할 지" 를 스스로 고르는 구조입니다.

<br>

- $$ \begin{aligned} \mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) & = \mathrm{softmax} \left( \frac{\mathbf{Q} \mathbf{K}^{\top}}{\sqrt{d_k}} \right) \mathbf{V} \\ \mathbf{Q} & = \varphi(\mathbf{x}_t) \mathbf{W}_Q, \; \; \mathbf{K} = \tau_\theta(\mathbf{c}) \mathbf{W}_K, \; \; \mathbf{V} = \tau_\theta(\mathbf{c}) \mathbf{W}_V \end{aligned} \tag{2.1} $$

<br>

- 작은 숫자로 계산해 보겠습니다. 영상 위치가 2개, 조건 토큰이 "차", "하늘", "의" 3개이고 $$ d_k = 2 $$ 라고 하겠습니다. 위치 1의 Query가 $$ (2, 0) $$, 위치 2의 Query가 $$ (0, 2) $$ 이고, 세 토큰의 Key가 차례로 $$ (2, 0) $$, $$ (0, 2) $$, $$ (0, 0) $$ 입니다.

<br>

| | 내적 / $$ \sqrt{2} $$ (차, 하늘, 의) | softmax (차, 하늘, 의) |
| --- | --- | --- |
| 위치 1 | 2.83, 0, 0 | **0.89**, 0.05, 0.05 |
| 위치 2 | 0, 2.83, 0 | 0.05, **0.89**, 0.05 |

<br>

- 위치 1의 출력은 $$ 0.89 \, \mathbf{V}_{\text{차}} + 0.05 \, \mathbf{V}_{\text{하늘}} + 0.05 \, \mathbf{V}_{\text{의}} $$ 가 됩니다. 이 위치는 "차" 를 그려야 한다는 정보를 주로 받는 것입니다. Query와 Key가 닮을수록 비율이 커지고, 어떤 Query와 Key를 만들지($$ \mathbf{W}_Q, \mathbf{W}_K $$)는 loss를 줄이면서 배웁니다. $$ \sqrt{d_k} $$ 로 나누는 것은 차원이 커질 때 내적도 커져서 softmax가 한 토큰에만 쏠리는 것을 막기 위해서입니다.

<br>

- **(3) 모든 block에 더하기** : [1편 9.4절](https://gaussian37.io/dl-concept-diffusion/#94-denoising-네트워크)에서 time embedding을 모든 Residual Block에 더했던 것처럼, 조건 feature를 각 해상도로 줄여서 **모든 Residual Block에 위치별로 더합니다.** concatenation은 조건이 네트워크의 맨 앞에서 한 번만 들어가므로, 깊은 U-Net에서는 뒤쪽 층까지 조건의 정보가 약해질 수 있습니다. 예제 5에서는 처음에 concatenation만 썼다가 조건을 충분히 쓰지 못하는 결과가 나왔고, 이 방식을 더해서 해결했습니다(7.5절).

<br>

| 응용 | 조건 $$ \mathbf{c} $$ | 넣는 방식 | 비고 |
| --- | --- | --- | --- |
| Text-to-Image | 텍스트 프롬프트 | Cross-attention | K, V = 텍스트 encoder의 **토큰 별** 출력 |
| Layout-to-Image | bounding box 목록 | Cross-attention | 객체 하나가 토큰 하나 |
| Semantic Synthesis (예제 4) | semantic map | Concat | 생성 대상 크기로 맞춤 |
| Super Resolution | 저해상도 영상 | Concat | 생성 대상 크기로 맞춤 |
| Inpainting | mask, mask 영역을 지운 영상 | Concat | 지운 영상만 넣으면 0이 "지운 값" 인지 "원래 검은색" 인지 모호하므로 mask를 함께 넣음 |
| 카메라 → 3D (예제 5) | 영상 + 캘리브레이션 | 3D 격자로 올린 뒤 Concat + 모든 block에 더하기 | 7.2절 |

<br>

## **3. Classifier-free guidance**

<br>

- 조건부 모델을 학습하면 조건을 **어느 정도** 따르는 표본이 나옵니다. 그런데 조건이 약하게 반영되면(관측과 덜 맞음) 더 강하게, 너무 강하게 반영되면(다양성이 사라짐) 더 약하게 조절하고 싶을 때가 있습니다. 이 조절을 학습을 다시 하지 않고 샘플링 단계에서 하는 방법이 `CFG (Classifier-Free Guidance)` 입니다.

<br>

- 논문 설명 영상 : Classifier-Free Diffusion Guidance

<br>
<center><iframe src="https://www.youtube.com/embed/tZYGyjFrt2Y" title="Classifier-Free Diffusion Guidance" width="800" height="450" style="border:0; max-width:100%;" allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen loading="lazy"></iframe></center>
<br>

### **3.1. score로 본 posterior**

<br>

- **먼저 보면 좋은 곳** : 베이즈 정리는 [1편 1.1절](https://gaussian37.io/dl-concept-diffusion/#11-두-종류의-생성), score와 노이즈 예측의 관계는 [1편 9.3절](https://gaussian37.io/dl-concept-diffusion/#93-한-step을-가우시안으로-근사할-수-있는-조건)
- [1편 9.3절](https://gaussian37.io/dl-concept-diffusion/#93-한-step을-가우시안으로-근사할-수-있는-조건)에서 노이즈 예측이 score $$ \nabla_{\mathbf{x}_t} \log p(\mathbf{x}_t) $$ 와 비례한다는 것을 봤습니다.

<br>

- $$ \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \approx - \sqrt{1 - \bar{\alpha}_t} \, \nabla_{\mathbf{x}_t} \log p(\mathbf{x}_t) \tag{3.1} $$

<br>

- 조건부 모델 $$ \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, \mathbf{c}) $$ 는 같은 방식으로 $$ \nabla \log p(\mathbf{x}_t \mid \mathbf{c}) $$ 를 추정합니다. 여기에 [1편 식 (1.1)](https://gaussian37.io/dl-concept-diffusion/#11-두-종류의-생성)의 베이즈 정리를 적용하고 양변에 log를 씌웁니다.

<br>

- $$ p(\mathbf{x}_t \mid \mathbf{c}) = \frac{p(\mathbf{x}_t) \, p(\mathbf{c} \mid \mathbf{x}_t)}{p(\mathbf{c})} \quad \Rightarrow \quad \log p(\mathbf{x}_t \mid \mathbf{c}) = \log p(\mathbf{x}_t) + \log p(\mathbf{c} \mid \mathbf{x}_t) - \log p(\mathbf{c}) $$

<br>

- 곱셈과 나눗셈이 덧셈과 뺄셈으로 바뀌었습니다. 이제 $$ \mathbf{x}_t $$ 로 미분하면, $$ p(\mathbf{c}) $$ 에는 $$ \mathbf{x}_t $$ 가 들어 있지 않으므로 마지막 항이 0이 되어 사라집니다. 그래서 posterior의 score는 두 항의 합입니다.

<br>

- $$ \nabla \log p(\mathbf{x}_t \mid \mathbf{c}) = \underbrace{\nabla \log p(\mathbf{x}_t)}_{\text{prior}} + \underbrace{\nabla \log p(\mathbf{c} \mid \mathbf{x}_t)}_{\text{likelihood}} \tag{3.2} $$

<br>

- 첫 항은 "그럴 듯한 장면 쪽으로", 둘째 항은 "관측과 맞는 쪽으로" 미는 힘입니다.
- **숫자 예** : 값이 하나인 데이터가 두 무리로 나뉘어 있다고 하겠습니다. 원하는 조건 $$ \mathbf{c} $$ 의 데이터는 $$ \mathcal{N}(1, 0.5^2) $$, 다른 조건의 데이터는 $$ \mathcal{N}(-1, 0.5^2) $$ 이고 반씩 섞여 있습니다. 지금 위치가 $$ x = 0.2 $$ 라면 각 값은 다음과 같습니다.
    - 조건부 score : 가우시안의 score는 $$ -(x - \mu)/\sigma^2 $$ 이므로 $$ -(0.2 - 1)/0.25 = 3.2 $$ 입니다.
    - 무조건 score : 이 위치의 값이 $$ \mathbf{c} $$ 에서 나왔을 확률이 0.83이므로, 두 가우시안의 score를 그 비율로 섞으면 $$ 0.83 \times 3.2 + 0.17 \times (-4.8) \approx 1.86 $$ 입니다.
    - likelihood 항 : 둘의 차이인 $$ 3.2 - 1.86 = 1.34 $$ 입니다. 데이터 전체가 미는 힘에 "$$ \mathbf{c} $$ 쪽으로 더 가라" 는 힘 1.34가 더해진 것이 조건부 score입니다.

<br>

#### **먼저 나온 방법 : classifier guidance**

<br>

- likelihood 항 $$ \nabla \log p(\mathbf{c} \mid \mathbf{x}_t) $$ 을 얻는 가장 직접적인 방법은 **분류기를 따로 학습하는 것**입니다. 영상을 보고 조건(클래스)을 맞히는 분류기 $$ p_\phi(\mathbf{c} \mid \mathbf{x}_t) $$ 가 있으면, 그 log 확률을 입력 영상으로 미분해서 "어느 픽셀을 어떻게 바꾸면 이 클래스로 더 잘 보이는가" 를 얻을 수 있습니다. 식 (3.1)에 따라 노이즈 예측으로 바꾸면 다음과 같습니다.

<br>

- $$ \tilde{\boldsymbol{\epsilon}} = \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) - w \sqrt{1 - \bar{\alpha}_t} \; \nabla_{\mathbf{x}_t} \log p_\phi(\mathbf{c} \mid \mathbf{x}_t) $$

<br>

- 논문 설명 영상 : Diffusion Models Beat GANs on Image Synthesis

<br>
<center><iframe src="https://www.youtube.com/embed/mzDqRtJkfRo" title="Diffusion Models Beat GANs on Image Synthesis" width="800" height="450" style="border:0; max-width:100%;" allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen loading="lazy"></iframe></center>
<br>

- 이 방법에는 불편한 점이 있습니다. 보통의 분류기는 깨끗한 영상만 보고 학습했으므로 쓸 수 없고, **모든 노이즈 수준의 영상으로 분류기를 새로 학습**해야 합니다. 또 조건이 클래스가 아니라 문장이나 영상이면 분류기를 만들기 어렵습니다. 다음 절에서 볼 CFG는 분류기 없이 같은 항을 얻습니다.

<br>

### **3.2. likelihood 항만 키우기**

<br>

- 조건을 더 강하게 따르게 하려면 둘째 항에만 $$ w $$ 를 곱하면 됩니다. 분포로 보면 likelihood를 $$ w $$ 제곱하여 날카롭게 만든 $$ \tilde{p}(\mathbf{x} \mid \mathbf{c}) \propto p(\mathbf{x}) \, p(\mathbf{c} \mid \mathbf{x})^{w} $$ 를 목표로 하는 것입니다. 전체 확률을 1로 만드는 상수를 $$ Z $$ 라고 하고 log를 씌워 미분하면 바로 확인됩니다. $$ Z $$ 는 $$ \mathbf{x} $$ 와 무관하므로 사라지고, 제곱의 지수 $$ w $$ 는 log 앞으로 나옵니다.

<br>

- $$ \nabla \log \tilde{p} = \nabla \left( \log p(\mathbf{x}) + w \log p(\mathbf{c} \mid \mathbf{x}) - \log Z \right) = \nabla \log p(\mathbf{x}) + w \, \nabla \log p(\mathbf{c} \mid \mathbf{x}) $$

<br>

- $$ p(\mathbf{c} \mid \mathbf{x}) $$ 는 0과 1 사이의 값이므로 거듭제곱하면 작은 값이 더 크게 줄어듭니다. $$ w = 2 $$ 이면 0.9는 0.81이 되지만 0.5는 0.25가 됩니다. 조건에 맞는지 애매한 곳의 확률이 먼저 깎이는 것입니다. 이제 likelihood 항을 분류기 없이 구합니다.

<br>

- $$ \begin{aligned} & \nabla \log p(\mathbf{x}_t) + w \, \nabla \log p(\mathbf{c} \mid \mathbf{x}_t) \\ & = \nabla \log p(\mathbf{x}_t) + w \left( \nabla \log p(\mathbf{x}_t \mid \mathbf{c}) - \nabla \log p(\mathbf{x}_t) \right) \end{aligned} \tag{3.3} $$

<br>

- 등호는 식 (3.2)를 likelihood 항에 대해 풀어서 넣은 것입니다. 우변에는 **조건부 score와 무조건 score만** 있으므로, 별도의 분류기(classifier) 없이 계산할 수 있습니다. 이름이 classifier-free인 이유입니다. 양변에 $$ -\sqrt{1 - \bar{\alpha}_t} $$ 를 곱하면 식 (3.1)에 따라 세 개의 score가 각각 노이즈 예측으로 바뀝니다.

<br>

- $$ \tilde{\boldsymbol{\epsilon}} = \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, \varnothing) + w \left( \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, \mathbf{c}) - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, \varnothing) \right) \tag{3.4} $$

<br>

- $$ \varnothing $$ 는 "조건 없음" 입니다. $$ w $$ 에 따라 의미가 달라집니다.
    - $$ w = 0 $$ : 무조건 모델 (prior만)
    - $$ w = 1 $$ : 보통의 조건부 모델 (guidance 없음)
    - $$ w > 1 $$ : 조건부 방향으로 더 밀어냄 (조건을 더 강하게 따름)
- 무조건 예측에서 조건부 예측으로 가는 화살표를 그리고, 그 화살표를 $$ w $$ 배로 늘린 곳을 쓰는 것입니다. 앞의 숫자 예에서 $$ w = 2 $$ 이면 score는 $$ 1.86 + 2 \times 1.34 = 4.54 $$ 로, 조건부 score 3.2보다 더 세게 오른쪽으로 밀립니다.
- **논문이나 코드마다 $$ w $$ 의 기준이 다릅니다.** CFG 논문은 같은 식을 $$ (1 + w^{\prime}) \, \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, \mathbf{c}) - w^{\prime} \, \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, \varnothing) $$ 로 씁니다. 식 (3.4)를 정리한 $$ w \, \boldsymbol{\epsilon}_\theta(\mathbf{c}) + (1 - w) \, \boldsymbol{\epsilon}_\theta(\varnothing) $$ 와 비교하면 $$ w = 1 + w^{\prime} $$ 입니다. guidance가 없는 상태가 이 글에서는 $$ w = 1 $$, 논문에서는 $$ w^{\prime} = 0 $$ 입니다.
- **v-prediction 모델에서도 출력에 식 (3.4)를 그대로 적용하면 됩니다.** [1편 식 (8.9)](https://gaussian37.io/dl-concept-diffusion/#85-noise-schedule과-예측-대상--cosine-schedule-v-prediction)의 $$ \hat{\boldsymbol{\epsilon}} = b_t \mathbf{x}_t + a_t \hat{\mathbf{v}} $$ 를 조건부와 무조건 예측에 각각 넣어 보겠습니다.

<br>

- $$ \begin{aligned} \tilde{\boldsymbol{\epsilon}} & = (1 - w) \left( b_t \mathbf{x}_t + a_t \hat{\mathbf{v}}_{\varnothing} \right) + w \left( b_t \mathbf{x}_t + a_t \hat{\mathbf{v}}_{\mathbf{c}} \right) \\ & = b_t \mathbf{x}_t + a_t \left( (1 - w) \, \hat{\mathbf{v}}_{\varnothing} + w \, \hat{\mathbf{v}}_{\mathbf{c}} \right) \end{aligned} $$

<br>

- 두 계수의 합 $$ (1 - w) + w $$ 가 1이라서 $$ b_t \mathbf{x}_t $$ 는 $$ w $$ 와 관계없이 그대로 남습니다. 괄호 안이 바로 $$ \mathbf{v} $$ 에 식 (3.4)를 적용한 것이므로, $$ \mathbf{v} $$ 를 섞은 뒤 $$ \boldsymbol{\epsilon} $$ 으로 바꾸든 $$ \boldsymbol{\epsilon} $$ 으로 바꾼 뒤 섞든 결과가 같습니다. 3편의 flow matching도 출력과 $$ \boldsymbol{\epsilon} $$ 이 같은 모양의 일차식으로 연결되므로 마찬가지입니다.

<br>

#### **CFG는 정확한 식이 아니라 근사입니다**

<br>

- 식 (3.3)은 노이즈가 없는 $$ t = 0 $$ 에서는 날카롭게 만든 분포 $$ \tilde{p} $$ 의 score와 정확히 같습니다. 하지만 생성은 노이즈가 많은 곳에서 시작하고, 그때 필요한 것은 "$$ \tilde{p} $$ 에 노이즈를 섞은 분포" 의 score입니다. 두 분포를 나란히 적어 보면 다릅니다.

<br>

- $$ \begin{aligned} \text{필요한 것 : } & \int q(\mathbf{x}_t \mid \mathbf{x}_0) \, p(\mathbf{x}_0)^{1 - w} \, p(\mathbf{x}_0 \mid \mathbf{c})^{w} \, d\mathbf{x}_0 \\ \text{CFG가 쓰는 것 : } & \left( \int q(\mathbf{x}_t \mid \mathbf{x}_0) \, p(\mathbf{x}_0) \, d\mathbf{x}_0 \right)^{1 - w} \left( \int q(\mathbf{x}_t \mid \mathbf{x}_0) \, p(\mathbf{x}_0 \mid \mathbf{c}) \, d\mathbf{x}_0 \right)^{w} \end{aligned} $$

<br>

- 위는 거듭제곱을 먼저 하고 노이즈를 섞은 것이고, 아래는 노이즈를 먼저 섞고 거듭제곱한 것입니다(둘 다 전체 확률을 1로 만드는 상수는 생략했습니다. $$ p(\mathbf{x}) \, p(\mathbf{c} \mid \mathbf{x})^w \propto p(\mathbf{x})^{1 - w} \, p(\mathbf{x} \mid \mathbf{c})^w $$ 는 베이즈 정리입니다). 제곱의 평균과 평균의 제곱이 다르듯이 **적분과 거듭제곱은 순서를 바꿀 수 없으므로** $$ w = 0, 1 $$ 이 아니면 두 식은 일반적으로 다릅니다.
- 얼마나 다른지 앞의 1차원 예로 확인했습니다. 두 가우시안의 score는 정확히 계산할 수 있으므로 네트워크의 오차가 섞이지 않습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/cfg_toy.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

| $$ w $$ | 목표 $$ \tilde{p} $$ 의 평균, 표준편차 | CFG로 뽑은 표본의 평균, 표준편차 |
| --- | --- | --- |
| 1 | 1.00, 0.50 | 1.00, 0.50 |
| 2 | 1.04, 0.47 | **1.32, 0.36** |
| 4 | 1.06, 0.45 | **1.68, 0.29** |
| 8 | 1.09, 0.43 | **2.13, 0.25** |

<br>

- $$ w = 1 $$ 에서는 원하는 조건의 분포를 그대로 뽑습니다. $$ w $$ 를 키우면 목표로 삼은 분포는 거의 변하지 않는데, CFG의 표본은 **조건의 중심인 1을 지나쳐 다른 조건에서 더 먼 쪽으로 밀려나고**, 폭도 절반까지 좁아집니다. $$ w = 8 $$ 의 평균 2.13보다 큰 값은 원하는 조건의 실제 데이터에서 1% 남짓뿐입니다.
- 실제 영상에서 $$ w $$ 를 크게 했을 때 색과 대비가 과하게 진해지고 결과가 서로 비슷해지는 것과 같은 방향의 현상입니다. 그래서 CFG는 엄밀한 유도라기보다 **조건을 강조하는 데 잘 동작하는 근사**로 보는 것이 맞습니다. 예제 4에서 실제 영상으로 이를 측정합니다.

<br>

### **3.3. 하나의 네트워크로 두 score를 학습하기**

<br>

- 식 (3.4)에는 조건부와 무조건 예측이 모두 필요하지만 네트워크를 두 개 학습할 필요는 없습니다. 학습할 때 일정 확률(이 글에서는 10%)로 조건을 지워서($$ \mathbf{c} \to \varnothing $$, 구현에서는 조건 입력을 0으로) 넣으면, 같은 네트워크가 두 가지를 모두 배웁니다.
- 왜 그런지는 loss를 나누어 쓰면 보입니다. 조건을 지울 확률을 $$ p_\varnothing $$ 라고 하면 loss는 두 경우의 가중 평균입니다.

<br>

- $$ L = (1 - p_\varnothing) \, \mathbb{E} \left[ \lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, \mathbf{c}) \rVert^2 \right] + p_\varnothing \, \mathbb{E} \left[ \lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, \varnothing) \rVert^2 \right] $$

<br>

- 두 항은 네트워크에 **다른 입력**을 넣은 것이므로, 표현력이 충분하면 서로 방해하지 않고 각각 최소가 될 수 있습니다. 제곱 오차의 최적해는 "입력을 알 때의 평균" 입니다([1편 식 (1.2)](https://gaussian37.io/dl-concept-diffusion/#13-왜-regression이-아니라-생성-모델인가)). 첫 항에서는 $$ \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t, \mathbf{c}] $$, 즉 조건부 score를 배웁니다. 둘째 항에서는 $$ \varnothing $$ 가 어떤 조건이었는지 알려 주지 않으므로 모든 조건에 대해 평균 낸 $$ \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t] $$, 즉 무조건 score를 배웁니다. $$ p_\varnothing $$ 는 두 문제에 학습을 얼마나 나눠 쓸지만 정합니다.

<br>

```python
# 학습 : 10% 확률로 조건을 지움
keep = (torch.rand(B, device=device) >= 0.1).float().view(-1, 1, 1, 1)
out = model(xt, t, c * keep)
loss = ((out - v_target) ** 2).mean()

# 샘플링 : 식 (3.4). 조건부와 무조건을 한 batch로 계산
oc, ou = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([c, torch.zeros_like(c)])).chunk(2)
out = ou + w * (oc - ou)
```

<br>

- $$ w \neq 1 $$ 이면 매 step 네트워크를 두 번(batch 2배) 통과하므로 샘플링 비용이 약 2배가 됩니다.
- CFG에서 기대하는 효과는 다음과 같고, 예제 4에서는 이 기대를 학습 전에 **가설**로 적어 두고 확인합니다.
    - $$ w $$ 를 키우면 조건을 더 잘 따른다.
    - $$ w $$ 를 키우면 같은 조건에서 뽑은 표본끼리의 다양성이 줄어든다.
    - $$ w $$ 를 너무 키우면 영상이 부자연스러워진다.

<br>

## **4. Latent Diffusion과 CLIP : Stable Diffusion의 구조**

<br>

- 조건부 생성이 대규모로 쓰이게 된 데에는 압축된 공간에서 생성하는 `LDM (Latent Diffusion Model)` 과, 텍스트를 조건으로 쓰게 해 준 `CLIP` 의 역할이 큽니다. 둘을 합쳐 공개한 모델이 `Stable Diffusion` 입니다. 새로운 이론이 나오는 것이 아니라 **지금까지 본 부품을 조립한 것**이므로, 이 장에서는 각 부품이 어디에 들어가고 수식이 어떻게 바뀌는지를 정리합니다. 이 글의 예제는 픽셀(voxel) 공간에서 동작하지만, 3편 이후의 360° 예제에서는 압축 공간에서 생성하는 방법을 사용할 예정입니다.

<br>

- 논문 설명 영상 : High-Resolution Image Synthesis with Latent Diffusion Models

<br>
<center><iframe src="https://www.youtube.com/embed/VRtTxVCjoqk" title="High-Resolution Image Synthesis with Latent Diffusion Models" width="800" height="450" style="border:0; max-width:100%;" allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen loading="lazy"></iframe></center>
<br>
<center><img src="../assets/img/dl/concept/diffusion/ldm/sd_structure.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

| 그림의 부품 | 하는 일 | 자세히 다룬 곳 |
| --- | --- | --- |
| VAE encoder, decoder | 영상을 작은 latent로 줄이고 되돌림 | [1편 5장](https://gaussian37.io/dl-concept-diffusion/#5-vae--latent-variable과-elbo-1), 4.2절 |
| 노이즈 추가 | $$ \mathbf{z}_0 \to \mathbf{z}_t $$ 를 한 번에 계산 | [1편 6장](https://gaussian37.io/dl-concept-diffusion/#6-ddpm의-forward-process-1) |
| U-Net | latent에 섞인 노이즈를 예측 | [1편 8장](https://gaussian37.io/dl-concept-diffusion/#8-ε-prediction과-최종-loss-1), 9.4절 |
| CLIP 텍스트 encoder | 문장을 토큰별 벡터로 바꿈 | 4.3절 |
| Cross-attention | 텍스트 벡터를 U-Net에 넣음 | 2장 |
| CFG | 조건을 더 강하게 따르게 함 | 3장 |
| DDIM | 적은 step으로 생성 | [1편 10장](https://gaussian37.io/dl-concept-diffusion/#10-ddim--같은-모델-다른-샘플링-1) |

<br>

### **4.1. 픽셀 공간 diffusion의 문제**

<br>

- 지금까지의 diffusion은 픽셀 공간에서 동작합니다. 여기에는 두 가지 문제가 있습니다.
- **첫째는 비용입니다.** $$ 512 \times 512 \times 3 $$ 영상은 숫자가 약 79만 개입니다. 이 크기의 영상을 학습할 때마다, 그리고 생성할 때는 수십에서 수천 번 U-Net에 통과시켜야 합니다.
- **둘째는 loss가 중요하게 보는 것과 사람이 중요하게 보는 것이 다르다는 점입니다.** 픽셀 하나만 떼어 놓으면 "어떤 색" 이라는 것 말고는 아무 의미가 없습니다. 자동차인지 도로인지는 픽셀들이 모인 모양에 있습니다. 그런데 MSE는 픽셀을 하나씩 비교해서 더할 뿐입니다. 직접 그린 도로 그림으로 확인해 보겠습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ldm/pixel_vs_meaning.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 가운데는 물체의 모양과 위치를 그대로 두고 색만 저녁처럼 바꾼 것이고, 오른쪽은 흐리게 만든 것입니다. 사람이 보기에는 가운데가 원본과 "같은 장면" 이고, 오른쪽은 차의 종류도 차선도 알아보기 어렵습니다. 하지만 픽셀 MSE는 **가운데가 오른쪽보다 약 10배 큽니다.** 픽셀 기준으로는 흐린 그림이 훨씬 "정답에 가까운" 것입니다.
- 물론 diffusion은 완성된 영상끼리 MSE를 재는 것이 아니라 노이즈를 맞히므로 이 문제가 그대로 나타나지는 않습니다. 하지만 모든 픽셀의 오차를 똑같이 다루는 것은 같아서, 사람이 거의 알아차리지 못하는 미세한 고주파 성분을 맞추는 데에도 모델 용량과 계산을 씁니다. LDM 논문은 이를 "지각적(perceptual) 압축은 오토인코더에 맡기고, diffusion은 의미적(semantic) 구조를 학습하는 데 집중하자" 는 방향으로 해결합니다.

<br>

### **4.2. Latent space에서 diffusion**

<br>

- 먼저 학습한 오토인코더의 encoder $$ \mathcal{E} $$ 로 영상을 $$ \mathbf{z}_0 = \mathcal{E}(\mathbf{x}) $$ 로 압축하고, diffusion은 $$ \mathbf{z}_0 $$ 에 대해 수행합니다. 생성이 끝나면 decoder $$ \mathcal{D} $$ 로 영상을 복원합니다. [1편 5장](https://gaussian37.io/dl-concept-diffusion/#5-vae--latent-variable과-elbo-1)의 VAE와 달리 latent가 벡터 하나가 아니라 **가로, 세로가 있는 작은 feature map**입니다. 합성곱 신경망으로 압축하므로 위치 관계가 남아 있고, 그래서 U-Net을 그대로 쓸 수 있습니다.
- $$ 512 \times 512 \times 3 $$ 영상을 8배 줄여 $$ 64 \times 64 \times 4 $$ 로 만들면 숫자의 개수가 48분의 1이 됩니다. 얼마나 줄일지는 균형의 문제입니다. LDM 논문의 실험에서는 4배나 8배가 가장 좋았습니다. 1~2배로 적게 줄이면 압축의 이점이 없어 학습이 느리고, 32배로 줄이면 오토인코더에서 이미 정보가 사라져 품질이 더 올라가지 않습니다.

<br>

#### **조건과 latent가 들어가면 수식은 어떻게 바뀌는가**

<br>

- **먼저 보면 좋은 곳** : ELBO가 처음이라면 [1편 5.5절](https://gaussian37.io/dl-concept-diffusion/#55-elbo-항등식), diffusion의 ELBO를 네 단계로 전개하는 과정은 [1편 7.3절](https://gaussian37.io/dl-concept-diffusion/#73-elbo를-세-종류의-항으로-쪼개기), 노이즈 예측 loss로 바꾸는 과정은 [1편 8.2절](https://gaussian37.io/dl-concept-diffusion/#82-μ̃ₜ를-노이즈로-다시-쓰기)
- 1편에서 유도한 식을 처음부터 다시 풀어야 할 것 같지만, 확인해 보면 **바꿀 곳이 거의 없습니다.** 키우려는 값부터 다시 적습니다. 1편에서는 $$ \log p_\theta(\mathbf{x}_0) $$ 였고, 여기서는 "조건 $$ \mathbf{c} $$ 가 주어졌을 때 이 latent가 나올 가능성" 인 $$ \log p_\theta(\mathbf{z}_0 \mid \mathbf{c}) $$ 입니다. [1편 5.5절](https://gaussian37.io/dl-concept-diffusion/#55-elbo-항등식)과 똑같은 순서로 전개합니다.

<br>

- $$ \begin{aligned} \log p_\theta(\mathbf{z}_0 \mid \mathbf{c}) & = \int q(\mathbf{z}_{1:T} \mid \mathbf{z}_0) \, \log p_\theta(\mathbf{z}_0 \mid \mathbf{c}) \, d\mathbf{z}_{1:T} = \int q(\mathbf{z}_{1:T} \mid \mathbf{z}_0) \, \log \frac{p_\theta(\mathbf{z}_{0:T} \mid \mathbf{c})}{p_\theta(\mathbf{z}_{1:T} \mid \mathbf{z}_0, \mathbf{c})} \, d\mathbf{z}_{1:T} \\ & = \underbrace{\mathbb{E}_{q(\mathbf{z}_{1:T} \mid \mathbf{z}_0)} \left[ \log \frac{p_\theta(\mathbf{z}_{0:T} \mid \mathbf{c})}{q(\mathbf{z}_{1:T} \mid \mathbf{z}_0)} \right]}_{\text{ELBO}} + D_{\mathrm{KL}} \left( q(\mathbf{z}_{1:T} \mid \mathbf{z}_0) \parallel p_\theta(\mathbf{z}_{1:T} \mid \mathbf{z}_0, \mathbf{c}) \right) \end{aligned} $$

<br>

- 첫 줄의 둘째 등호는 조건부 확률의 정의 $$ p_\theta(\mathbf{z}_{1:T} \mid \mathbf{z}_0, \mathbf{c}) = p_\theta(\mathbf{z}_{0:T} \mid \mathbf{c}) / p_\theta(\mathbf{z}_0 \mid \mathbf{c}) $$ 입니다. $$ \mathbf{c} $$ 는 처음부터 끝까지 **고정된 채 따라다니기만** 하므로 확률의 규칙이 그대로 성립합니다.
- 여기서 $$ \mathbf{c} $$ 가 **어디에 붙고 어디에 붙지 않는지**가 중요합니다. 모델 $$ p_\theta $$ 에는 모두 붙지만, 노이즈를 더하는 $$ q $$ 에는 붙지 않습니다. 고양이 사진이든 도로 사진이든 노이즈를 섞는 방법은 똑같기 때문입니다. 그래서 [1편 7장](https://gaussian37.io/dl-concept-diffusion/#7-ddpm의-elbo-전개-1)의 정답 분포 $$ q(\mathbf{z}_{t-1} \mid \mathbf{z}_t, \mathbf{z}_0) $$ 와 그 평균, 분산([1편 식 (7.6)](https://gaussian37.io/dl-concept-diffusion/#74-정답을-아는-역방향-분포-qxₜ--xₜ-x))을 하나도 바꾸지 않고 씁니다.
- 나머지도 [1편 7.3절](https://gaussian37.io/dl-concept-diffusion/#73-elbo를-세-종류의-항으로-쪼개기)의 네 단계를 그대로 거치면 됩니다. reverse process는 $$ p_\theta(\mathbf{z}_{0:T} \mid \mathbf{c}) = p(\mathbf{z}_T) \prod_{t} p_\theta(\mathbf{z}_{t-1} \mid \mathbf{z}_t, \mathbf{c}) $$ 로 쪼개집니다. 시작점 $$ p(\mathbf{z}_T) $$ 는 순수한 노이즈라서 조건과 무관합니다. 결과는 다음과 같습니다.

<br>

- $$ \begin{aligned} -\text{ELBO} = & \; -\mathbb{E}_{q} \left[ \log p_\theta(\mathbf{z}_0 \mid \mathbf{z}_1, \mathbf{c}) \right] + D_{\mathrm{KL}} \left( q(\mathbf{z}_T \mid \mathbf{z}_0) \parallel p(\mathbf{z}_T) \right) \\ & \; + \sum_{t=2}^{T} \mathbb{E}_{q} \left[ D_{\mathrm{KL}} \left( q(\mathbf{z}_{t-1} \mid \mathbf{z}_t, \mathbf{z}_0) \parallel p_\theta(\mathbf{z}_{t-1} \mid \mathbf{z}_t, \mathbf{c}) \right) \right] \end{aligned} $$

<br>

- [1편 식 (7.4)](https://gaussian37.io/dl-concept-diffusion/#73-elbo를-세-종류의-항으로-쪼개기)와 비교하면 $$ \mathbf{x} $$ 가 $$ \mathbf{z} $$ 로 바뀌고 $$ p_\theta $$ 에 $$ \mathbf{c} $$ 가 붙었을 뿐입니다. 이제 $$ p_\theta(\mathbf{z}_{t-1} \mid \mathbf{z}_t, \mathbf{c}) $$ 를 가우시안으로 두고, 평균을 만드는 네트워크의 입력에 $$ \mathbf{c} $$ 를 추가합니다. [1편 8장](https://gaussian37.io/dl-concept-diffusion/#8-ε-prediction과-최종-loss-1)의 계산은 네트워크의 입력이 무엇인지 따지지 않으므로 결과가 $$ w_t \lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{z}_t, t, \mathbf{c}) \rVert^2 $$ 로 같고, 가중치 $$ w_t $$ 를 버리는 것도 같습니다. 조건을 임베딩하는 네트워크를 $$ \tau_\theta $$ 로 쓰면 최종 loss는 다음과 같습니다.

<br>

- $$ L_{\text{LDM}} = \mathbb{E}_{t, \; \mathbf{z}_0 = \mathcal{E}(\mathbf{x}), \; \mathbf{c}, \; \boldsymbol{\epsilon}} \left[ \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta \left( \mathbf{z}_t, t, \tau_\theta(\mathbf{c}) \right) \right\|^2 \right] \tag{4.1} $$

<br>

- 정리하면 바뀐 곳은 세 군데뿐입니다.

<br>

| | 1편 (픽셀, 조건 없음) | 여기 (latent, 조건 있음) | 바뀌는 이유 |
| --- | --- | --- | --- |
| 키우는 값 | $$ \log p_\theta(\mathbf{x}_0) $$ | $$ \log p_\theta(\mathbf{z}_0 \mid \mathbf{c}) $$ | 생성 대상과 문제가 바뀜 |
| 정답 분포 | $$ q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) $$ | $$ q(\mathbf{z}_{t-1} \mid \mathbf{z}_t, \mathbf{z}_0) $$ | 노이즈 추가는 조건과 무관하므로 $$ \mathbf{c} $$ 없음 |
| 네트워크 | $$ \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) $$ | $$ \boldsymbol{\epsilon}_\theta(\mathbf{z}_t, t, \tau_\theta(\mathbf{c})) $$ | 입력에 조건 추가 |

<br>

#### **학습 순서 : 오토인코더를 먼저**

<br>

- 학습 순서에서 주의할 점은 **오토인코더를 먼저 학습하고 고정한 다음** diffusion을 학습한다는 것입니다. diffusion이 맞혀야 하는 타깃 분포가 $$ \mathbf{z}_0 = \mathcal{E}(\mathbf{x}) $$ 이므로, $$ \mathcal{E} $$ 가 함께 변하면 타깃이 계속 움직이기 때문입니다. 식 (4.1)만으로 $$ \mathcal{E} $$ 까지 학습시키면 더 나쁜 일도 생길 수 있습니다. 모든 영상을 같은 $$ \mathbf{z}_0 $$ 로 보내면 노이즈를 맞히기가 아주 쉬워지므로, encoder가 정보를 버리는 쪽으로 loss를 줄일 수 있습니다.
- 또한 latent의 크기가 제멋대로 커지지 않도록 오토인코더에 아주 약한 KL 정규화를 걸고, latent에 상수(Stable Diffusion v1은 0.18215)를 곱해 분산을 1 근처로 맞춥니다. [1편 6.1절](https://gaussian37.io/dl-concept-diffusion/#61-한-step의-정의)의 분산 유지 설계와 맞추기 위함입니다. KL이 약하므로 $$ \mathbf{z}_0 $$ 의 분포는 $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 와 다르고, [1편 5장](https://gaussian37.io/dl-concept-diffusion/#5-vae--latent-variable과-elbo-1)처럼 $$ \mathcal{N}(\mathbf{0}, \mathbf{I}) $$ 에서 바로 뽑아 decoder에 넣으면 제대로 된 영상이 나오지 않습니다. **그 차이를 메우는 것이 diffusion의 일**입니다. VAE는 압축을, diffusion은 분포를 맡는 분업입니다.
- 생성 품질의 상한이 **오토인코더의 복원 품질**로 정해진다는 점도 중요합니다. diffusion이 완벽해도 decoder가 복원하지 못하는 세부는 나올 수 없습니다. 그래서 latent 방식을 쓸 때는 오토인코더의 복원 품질을 먼저 따로 확인해야 합니다.

<br>

### **4.3. CLIP**

<br>

- 논문 설명 영상 : Learning Transferable Visual Models From Natural Language Supervision

<br>
<center><iframe src="https://www.youtube.com/embed/pAV_aXLzFQc" title="Learning Transferable Visual Models From Natural Language Supervision" width="800" height="450" style="border:0; max-width:100%;" allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen loading="lazy"></iframe></center>
<br>

- Text-to-Image에서 텍스트를 임베딩하는 데 널리 쓰이는 것이 `CLIP (Contrastive Language-Image Pre-training)` 입니다. 인터넷에서 모은 약 4억 개의 (영상, 텍스트) 쌍으로, **짝이 맞는 영상과 텍스트의 임베딩은 가깝게, 짝이 아닌 것은 멀게** 학습합니다. 순서대로 보겠습니다.

<br>

- **(1) 문장과 영상을 각각 벡터 하나로 만듭니다.** 텍스트 encoder는 Transformer이고, 문장 끝을 나타내는 토큰(EOS) 위치의 출력을 문장의 대표로 씁니다. 앞의 토큰만 볼 수 있는 구조라서 맨 끝의 토큰만이 문장 전체를 본 유일한 위치이기 때문입니다. 영상 encoder는 ViT라면 맨 앞에 붙인 class 토큰의 출력을, CNN이라면 마지막 feature map을 attention으로 모은 값을 씁니다.
- **(2) 두 벡터를 같은 차원으로 projection 하고 길이를 1로 맞춥니다.** 이것을 $$ \mathbf{u}_i $$ (영상), $$ \mathbf{v}_j $$ (텍스트)라고 하겠습니다. 길이가 1이므로 내적 $$ \mathbf{u}_i^{\top} \mathbf{v}_j $$ 가 곧 cosine 유사도입니다.
- **(3) batch 안의 모든 조합의 유사도를 구하고 온도로 키웁니다.** $$ N $$ 개의 쌍이면 $$ N \times N $$ 표 $$ s_{i j} = e^{\kappa} \, \mathbf{u}_i^{\top} \mathbf{v}_j $$ 가 만들어집니다. 대각선이 짝이 맞는 칸입니다. $$ \kappa $$ 는 학습되는 숫자 하나이고, 지수를 씌운 것은 곱하는 값을 항상 양수로 유지하기 위해서입니다.
- **(4) 대각선이 가장 크도록 학습합니다.**

<br>

- $$ L_{\text{CLIP}} = \frac{1}{2 N} \sum_{i=1}^{N} \left( -\log \frac{e^{s_{i i}}}{\sum_{j} e^{s_{i j}}} - \log \frac{e^{s_{i i}}}{\sum_{j} e^{s_{j i}}} \right) \tag{4.2} $$

<br>

- 첫 항은 "영상 $$ i $$ 에 맞는 텍스트를 $$ N $$ 개 중에서 고르는" 분류(표의 가로 방향), 둘째 항은 "텍스트 $$ i $$ 에 맞는 영상을 고르는" 분류(세로 방향)의 cross-entropy입니다. [1편 3장](https://gaussian37.io/dl-concept-diffusion/#3-mle-관점으로-다시-보는-딥러닝-1)의 관점으로 보면 $$ N $$ 개 후보에 대한 Categorical 분포의 NLL을 양방향으로 더한 것입니다. 한 방향만 학습하면 예를 들어 어떤 영상과도 유사도가 높게 나오는 텍스트가 생겨도 다른 방향에서 걸러내지 못하므로 둘 다 봅니다.
- **온도가 왜 필요한지**는 숫자를 넣어 보면 보입니다. 영상 하나와 세 문장의 cosine 유사도가 $$ (0.9, 0.3, 0.1) $$ 이고 첫 문장이 정답이라고 하겠습니다.

<br>

| 곱하는 값 $$ e^{\kappa} $$ | softmax 출력 |
| --- | --- |
| 1 | (0.50, 0.28, 0.22) |
| 5 | (0.94, 0.05, 0.02) |
| 20 | (1.00, 0.00, 0.00) |

<br>

- cosine 유사도는 $$ -1 $$ 과 $$ 1 $$ 사이에 갇혀 있어서, 그대로 softmax에 넣으면 아무리 잘 맞혀도 출력이 밋밋합니다. CLIP처럼 $$ N = 32768 $$ 이면 정답이 1, 나머지가 모두 $$ -1 $$ 인 완벽한 경우에도 정답 확률이 $$ e / (e + 32767 \, e^{-1}) \approx 0.0002 $$ 밖에 되지 않습니다. 유사도를 키워 주어야 softmax가 뾰족해져서 학습 신호가 살아납니다. 얼마나 키울지는 모델이 스스로 정하게 합니다.

<br>

- 이렇게 학습하면 텍스트 임베딩이 영상의 의미를 담게 되므로, 따로 학습하지 않고도(zero-shot) 분류를 할 수 있습니다. 클래스 이름을 "A photo of a {label}." 같은 문장으로 바꿔 모두 임베딩해 두고, 분류할 영상의 임베딩과 내적이 가장 큰 문장을 고르면 됩니다. 클래스를 추가하고 싶으면 문장을 하나 더 넣으면 됩니다.
- Stable Diffusion은 CLIP의 **텍스트 encoder만** 가져와 고정해서 사용합니다. 이 때 문장 전체의 임베딩 하나가 아니라 **각 토큰 위치의 출력 전체**를 식 (2.1)의 K, V로 사용합니다. "빨간 차와 파란 버스" 같은 문장에서 영상의 각 위치가 필요한 단어를 골라 볼 수 있어야 하기 때문입니다.

<br>

### **4.4. 같은 구조로 할 수 있는 일들**

<br>

- 조건의 종류와 넣는 방법만 바꾸면 같은 구조로 여러 문제를 풀 수 있습니다. 2장의 표를 "무엇이 어디로 들어가는가" 기준으로 다시 정리합니다.

<br>

| 응용 | VAE encoder 입력 (학습할 때) | 조건 입력 | 조건 encoder $$ \tau_\theta $$ | 넣는 방법 |
| --- | --- | --- | --- | --- |
| Text-to-Image | 만들고 싶은 영상 | 문장 | Transformer (SD는 CLIP) | Cross-attention |
| Layout-to-Image | 만들고 싶은 영상 | 상자 목록 (위치 + 클래스) | Transformer | Cross-attention |
| Semantic Synthesis | 만들고 싶은 영상 | latent 크기로 줄인 semantic map | 없음 (그대로) | 채널 concat |
| Super Resolution | 고해상도 영상 | 저해상도 영상 | 없음 (그대로) | 채널 concat |
| Inpainting | 지워지지 않은 원본 영상 | mask, mask 영역을 지운 영상 | 없음 (그대로) | 채널 concat |

<br>

- **생성할 때는 다섯 가지 모두 VAE encoder를 쓰지 않습니다.** $$ \mathbf{z}_T $$ 는 노이즈에서 바로 뽑고, 마지막에 decoder만 사용합니다. 조건 영상을 latent로 바꾸는 데 쓰는 경우는 예외입니다(4.6절의 inpainting).
- **두 방법의 갈림길은 조건과 영상의 위치가 맞는가**입니다. semantic map의 왼쪽 위는 영상의 왼쪽 위에 해당하므로 그냥 이어 붙이면 됩니다. 문장에는 그런 위치가 없으므로 cross-attention으로 관계를 찾게 합니다.
- attention의 Q, K, V로 보면 차이가 분명합니다. 두 방법 모두 feature map의 각 위치를 토큰 하나로 봅니다(patch 크기가 $$ 1 \times 1 $$ 인 ViT와 같습니다).
    - **Cross-attention** : Q는 feature map의 각 위치, K와 V는 조건 토큰입니다. $$ 64 \times 64 $$ feature map과 77개 토큰이라면 $$ 4096 \times 77 $$ 크기의 attention 표가 만들어지고, 각 행이 "이 위치는 어느 단어를 얼마나 볼까" 입니다.
    - **Concat** : 조건이 이미 입력 채널에 섞여 있으므로 cross-attention이 필요 없습니다. Q, K, V가 모두 feature map에서 나오는 self-attention만 있습니다.
- **Super Resolution의 크기 맞추기**는 우연히 딱 맞습니다. LDM 논문의 설정에서 $$ 256 \times 256 $$ 영상을 4배 줄이는 오토인코더를 쓰면 latent가 $$ 64 \times 64 $$ 이고, 조건인 저해상도 영상도 $$ 64 \times 64 $$ 라서 그대로 이어 붙일 수 있습니다.
- **Inpainting에서 mask를 따로 넣는 이유**는 2장의 표에 적은 대로입니다. 지운 자리를 0으로 채운 영상만 주면 그 0이 지워진 자리인지, 원래 그런 값이었는지 구분할 수 없습니다.

<br>

- 이런 모델이 정말 새로운 영상을 만드는지, 학습 데이터를 외워서 내놓는지도 확인해야 합니다. 자주 쓰는 방법은 생성한 영상을 학습된 분류 네트워크의 feature로 바꾸고, **feature 공간에서 가장 가까운 학습 영상**을 나란히 놓아 보는 것입니다. 픽셀 거리로 찾으면 4.1절에서 본 것처럼 의미가 다른 영상이 뽑힐 수 있어서 feature를 씁니다. 1편의 예제 1~3에서 가장 가까운 학습 영상을 보여 준 것이 같은 이유입니다.

<br>

### **4.5. 작은 규모로 직접 구현할 때의 참고 사항**

<br>

- **오토인코더와 텍스트 encoder는 사전 학습된 것을 고정해서 씁니다.** Stable Diffusion의 VAE(예: `stabilityai/sd-vae-ft-mse`, 가로세로 8배 축소, 4채널 latent)와 CLIP 텍스트 encoder(`openai/clip-vit-large-patch14`)를 그대로 가져오면 diffusion U-Net만 학습하면 됩니다.
- **latent와 텍스트 임베딩은 미리 계산해 저장해 둡니다.** 두 모델이 고정되어 있으므로 매 iteration마다 다시 통과시킬 필요가 없고, 학습 속도가 크게 빨라집니다.
- **latent scaling을 잊지 않습니다.** encode 후 0.18215를 곱하고 decode 전에 다시 나눕니다. 빠뜨리면 latent의 분산이 1과 크게 달라져서 noise schedule과 맞지 않습니다.
- **영상 해상도는 latent 해상도에서 거꾸로 정합니다.** 8배 축소 VAE에 $$ 64 \times 64 $$ 영상을 넣으면 latent가 $$ 8 \times 8 $$ 이 되어 U-Net에서 해상도를 여러 번 줄일 수 없습니다. latent가 $$ 32 \times 32 $$ 정도는 되어야 4단계 U-Net을 쓸 수 있습니다.
- **조건의 다양성이 곧 모델의 표현력입니다.** 클래스 이름으로 만든 몇 개의 고정 문장으로만 학습하면, 입력은 텍스트지만 사실상 class-conditional 모델이 됩니다.

<br>

### **4.6. 사실 관계 정리**

<br>

- **LDM과 Stable Diffusion의 텍스트 encoder** : LDM 논문의 text-to-image 모델은 BERT tokenizer와 함께 처음부터 학습한 Transformer를 조건 encoder로 사용했고, 고정된 CLIP 텍스트 encoder를 쓴 것은 이후 공개된 Stable Diffusion v1입니다. LDM 논문은 2021년 12월, Stable Diffusion은 2022년 8월에 공개되었습니다.
- **Layout-to-Image의 조건 encoder** : LDM 논문에서는 bounding box를 토큰화하여 처음부터 학습한 Transformer $$ \tau_\theta $$ 에 넣습니다.
- **Inpainting 입력** : 공개된 Stable Diffusion inpainting 모델은 masked image를 resize 하는 대신 VAE encoder $$ \mathcal{E} $$ 로 latent를 만들어 concat 합니다(latent 4채널 + masked image latent 4채널 + mask 1채널 = 9채널 입력). mask만 latent 크기로 줄여서 넣습니다.
- **Cross-attention block의 구조** : Stable Diffusion 구현의 transformer block은 [self-attention → cross-attention → feed-forward] 순서이며, 각 sub-layer 앞에 LayerNorm이 있습니다.

<br>

## **5. 조건부 생성은 무엇으로 평가하는가**

<br>

- 1편에서는 "생성 분포가 실제 분포와 같은가" 하나만 보면 됐습니다. 조건부 생성에서는 같은 결과를 여러 방향에서 봐야 합니다. 이 글의 두 예제는 아래 항목을 모두 측정합니다.

<br>

| 무엇을 | 왜 | 예제 4 | 예제 5 |
| --- | --- | --- | --- |
| 사실적인가 | 조건을 따르더라도 결과가 부자연스러우면 쓸 수 없음 | 영상 KID | 3D를 렌더링한 영상의 KID |
| 조건과 맞는가 | posterior의 정의 | 생성 영상을 segmentation 네트워크로 분할한 mIoU | 정답 3D와의 IoU |
| 조건을 실제로 쓰는가 | 조건을 무시하고 prior에서 그럴 듯한 결과만 내도 앞의 두 항목이 어느 정도 나올 수 있음 | 다른 장면의 조건을 넣었을 때와의 비 | 다른 장면의 영상을 넣었을 때와의 비 |
| regression보다 나은가 | 생성 모델을 쓰는 이유([1편 1.3절](https://gaussian37.io/dl-concept-diffusion/#13-왜-regression이-아니라-생성-모델인가)) | KID 비교 | IoU, KID 비교 |
| 표본 간 차이에 의미가 있는가 | posterior에서 뽑았다면 표본이 달라지는 곳이 불확실한 곳이어야 함 | 다양성 | 불일치 수준과 오차율의 관계 |

<br>

- 특히 세 번째 항목은 놓치기 쉽습니다. 예를 들어 도로 장면은 대부분 "가운데 도로, 양쪽 건물" 이므로 조건을 무시해도 정답과 어느 정도 겹칩니다. 그래서 **같은 테스트 장면에 다른 장면의 조건을 넣은 결과**를 기준선으로 두고, 진짜 조건을 넣었을 때 그보다 얼마나 나은 지를 비로 봅니다.

<br>

## **6. 예제 4 : segmentation map → 전방 카메라 영상**

<br>

- 예제 4는 [1편 예제 1](https://gaussian37.io/dl-concept-diffusion/#12-예제-1--노이즈--전방-카메라-영상-1)과 같은 해상도($$ 64 \times 128 $$), 같은 U-Net에 **segmentation map 조건만 더한** 예제입니다. 조건을 넣는 방법, CFG, regression과의 차이를 2D에서 먼저 확인합니다.

<br>

### **6.1. 데이터와 조건**

<br>

- Cityscapes는 정밀 라벨(`gtFine`) 약 5천 장과 거친 라벨(`gtCoarse`) 약 2만 장을 제공합니다. 학습에는 거친 라벨을 조건으로 씁니다. 대부분의 학습 영상에 거친 라벨만 있기도 하고, 거친 라벨은 경계가 대략적이고 빈 곳이 많아서 생성 모델이 채워야 할 부분이 남기 때문입니다.
- 라벨을 19개 평가 클래스 + "라벨 없음" 의 20채널로 바꾸고, $$ 64 \times 128 $$ 로 줄일 때 각 픽셀에 클래스 비율을 담습니다. 이것을 $$ \mathbf{x}_t $$ (3채널)와 이어 붙여 23채널을 U-Net에 넣습니다(2장의 concatenation).

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex4/ex4_data.png" alt="Drawing" style="width: 800px;"/></center>
<br>

- 왼쪽부터 실제 영상, 조건으로 쓰는 거친 라벨, 평가에만 쓰는 정밀 라벨입니다. 거친 라벨에는 기둥, 표지판 같은 작은 물체가 빠져 있거나 대략적인 모양만 있고, 차의 색이나 건물의 질감은 당연히 없습니다.
- 분할은 1편과 같은 원칙으로 도시가 겹치지 않게 했습니다. 검증 분할은 학습 중 시점 선택과 CFG 강도 $$ w $$ 선택에만 쓰는데, 처음에 한 도시만으로 검증 분할을 만들었다가 도시 하나에 치우칠 수 있어서 생성 결과를 보기 전에 3개 도시로 바꾸었습니다. 이 때 KID 기준도 검증 분할에 따라 달라지지 않도록 1편 예제 1과 같은 0.10으로 고정했습니다.

<br>

| 분할 | 출처 | 장수 |
| --- | --- | --- |
| 학습 | 공식 `train` + `train_extra` 중 아래 검증 도시 제외 | 22,168 |
| 검증 | `train_extra` 의 erlangen, dresden, konigswinter | 500 |
| 테스트 | 공식 `val` (1편 예제 1의 테스트와 같은 장면) | 500 |

<br>

### **6.2. 모델과 비교 대상**

<br>

- **조건부 diffusion** : 1편 예제 1과 같은 U-Net(입력 채널만 3 → 23, 17.2M), `v_cos`, 60,000 iteration, 10% 확률로 조건을 지워 CFG용 무조건 예측도 함께 학습합니다.
- **regression** : 같은 네트워크에 $$ \mathbf{x}_t = \mathbf{0} $$, $$ t = 0 $$ 을 넣고 조건에서 영상을 바로 L2로 맞히도록 학습합니다(30,000 iteration). [1편 식 (1.2)](https://gaussian37.io/dl-concept-diffusion/#13-왜-regression이-아니라-생성-모델인가)의 조건부 평균을 추정하는 모델입니다.
- **판정용 segmentation 네트워크 (judge)** : 생성 영상이 조건을 따르는 지 보기 위해, 실제 영상으로만 학습한 segmentation 네트워크(ImageNet ResNet18 + FPN 형태의 head)를 따로 둡니다. 생성 영상을 이 네트워크로 분할하고 테스트 장면의 **정밀 라벨**과 비교한 mIoU를 봅니다. 같은 judge를 실제 테스트 영상에 쓰면 mIoU 0.452가 나오며, 이것이 사실상의 상한입니다.

<br>

### **6.3. 통과 기준과 가설**

<br>

- 학습 전에 다음 네 가지 기준과 CFG에 대한 네 가지 가설을 정해 두었습니다. $$ w $$ 는 "0을 제외한 후보 중 **검증** KID가 가장 낮은 값" 으로 고른다는 규칙도 함께 정했습니다.

<br>

| 기준 | 내용 | 값 |
| --- | --- | --- |
| C1 사실성 | 선택한 $$ w $$, DDPM 1000 step의 테스트 KID | $$ \leq 0.10 $$ (1편 예제 1과 같은 값) |
| C2 조건 일치 | judge mIoU(생성) / judge mIoU(실제 영상) | $$ \geq 0.6 $$ |
| C3 조건 사용 | judge mIoU(자기 조건) / judge mIoU(다른 장면의 조건) | $$ \geq 2.0 $$ |
| C4 regression 대비 | 생성 KID &lt; regression KID | - |

<br>

| 가설 | 내용 |
| --- | --- |
| H1 | $$ w $$ 를 1에서 3으로 키우면 judge mIoU가 오른다 |
| H2 | $$ w $$ 를 1에서 3으로 키우면 같은 조건 표본끼리의 다양성이 줄어든다 |
| H3 | $$ w = 0 $$ (조건 무시)의 mIoU는 $$ w = 1 $$ 의 절반 이하이다 |
| H4 | $$ w = 5 $$ 의 KID는 선택한 $$ w $$ 의 KID보다 나쁘다 |

<br>

- 다양성은 같은 조건에서 뽑은 4장끼리의 특징 거리(1 − cosine 유사도) 평균입니다. regression은 항상 같은 영상을 내므로 0입니다.

<br>

### **6.4. 결과 : 통과**

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex4/ex4_compare.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 왼쪽부터 조건, 실제 영상, regression, 같은 조건에서 뽑은 diffusion 표본 3장입니다($$ w = 1 $$).
- **regression은 [1편 1.3절](https://gaussian37.io/dl-concept-diffusion/#13-왜-regression이-아니라-생성-모델인가)에서 예상한 그대로입니다.** 조건이 정해 주는 도로와 하늘의 배치는 맞지만, 차의 색, 건물의 질감처럼 조건이 정하지 못하는 부분은 가능한 답들의 평균이 되어 흐릿한 회색으로 뭉개집니다.
- **diffusion 표본은 조건의 배치를 따르면서 빈칸을 서로 다르게 채웁니다.** 같은 자리의 차가 표본마다 다른 색과 차종이고, 건물의 모양도 다릅니다. 각각은 선명하고 조건과 맞습니다.

<br>

| 기준 | 결과 | 기준값 | 판정 |
| --- | --- | --- | --- |
| C1 사실성 (KID, $$ w = 1 $$, DDPM 1000) | 0.041 ± 0.012 | $$ \leq 0.10 $$ | 통과 |
| C2 조건 일치 (0.368 / 0.452) | 0.81 | $$ \geq 0.6 $$ | 통과 |
| C3 조건 사용 (0.368 / 0.121) | 3.04 | $$ \geq 2.0 $$ | 통과 |
| C4 regression 대비 (KID) | 0.041 vs 1.77 | 생성 &lt; regression | 통과 |

<br>

- 네 기준을 모두 통과했습니다. 참고로 실제 검증 영상과 실제 테스트 영상 사이의 KID는 0.056입니다.
- C1의 0.041은 1편 예제 1의 무조건 생성(같은 테스트 500장 기준 0.080)보다 낮습니다. 다만 이것을 "조건부 모델이 더 좋은 생성 모델이다" 로 읽으면 안 됩니다. 조건부 모델은 **테스트 장면 각각의 배치를 조건으로 받으므로** 생성 영상들의 분포가 테스트 영상들의 분포에 가까워지는 것이 당연합니다.
- regression의 judge mIoU는 0.262로 diffusion(0.368)보다 낮습니다. 배치를 더 못 맞힌다기보다, judge가 선명한 실제 영상으로 학습되어서 흐릿한 영상을 잘 분할하지 못하는 영향이 큽니다. 이 지표는 조건 일치와 선명도를 함께 보고 있다는 점을 염두에 둬야 합니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex4/ex4_judge.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- judge로 실제 영상과 생성 영상을 분할한 예시입니다. 생성 영상의 분할 결과가 정밀 라벨의 배치와 잘 맞습니다.

<br>

### **6.5. CFG 강도에 따른 변화**

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex4/ex4_cfg_grid.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 같은 조건, 같은 시작 노이즈에서 $$ w $$ 만 바꾼 결과입니다. $$ w = 0 $$ 은 조건을 무시하므로 전혀 다른 장면이 나옵니다. $$ w $$ 를 키울수록 조건에 있는 표지판, 사람 같은 작은 물체가 또렷해지고, 동시에 색이 진해지고 대비가 강해집니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex4/ex4_cfg_metrics.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

| $$ w $$ | KID | judge mIoU | 다양성 |
| --- | --- | --- | --- |
| 0 | 0.190 | 0.089 | 0.116 |
| **1 (선택)** | **0.074** | 0.368 | 0.080 |
| 1.5 | 0.101 | 0.408 | 0.073 |
| 2 | 0.141 | 0.420 | 0.069 |
| 3 | 0.211 | 0.421 | 0.063 |
| 5 | 0.289 | 0.420 | 0.058 |

<br>

- 위 표는 테스트 장면, DDIM 50 step 기준입니다. 검증 KID가 가장 낮은 $$ w = 1 $$ 이 미리 정한 규칙으로 선택되었습니다.
- 네 가설이 모두 맞았습니다.
    - H1 : $$ w $$ 1 → 3에서 mIoU 0.368 → 0.421
    - H2 : 다양성 0.080 → 0.063
    - H3 : $$ w = 0 $$ 의 mIoU 0.089는 $$ w = 1 $$ 의 절반(0.184) 이하
    - H4 : $$ w = 5 $$ 의 KID 0.289는 $$ w = 1 $$ 의 0.074보다 나쁨
- 표에서 읽을 수 있는 것이 하나 더 있습니다. mIoU는 $$ w = 2 $$ 근처에서 0.42로 **포화**되는 반면, KID는 $$ w > 1 $$ 에서 계속 나빠집니다. 이 예제에서는 조건을 더 강하게 따르게 해서 얻는 것보다 사실성을 잃는 것이 큽니다. $$ w > 1 $$ 이면 목표로 삼는 분포부터 실제 데이터의 분포와 달라지고, 3.2절에서 본 것처럼 CFG는 그 목표보다도 더 멀리 밀어내므로, 실제 영상과의 거리인 KID가 커지는 것은 자연스러운 결과입니다.
- $$ w = 0 $$ 의 KID 0.190은 1편 예제 1의 무조건 전용 모델(같은 DDIM 50 step에서 0.134)보다 나쁩니다. 학습의 10%에서만 조건 없는 예측을 배웠기 때문으로 보입니다. CFG를 위해 함께 배운 무조건 예측은 전용 무조건 모델만큼 좋지 않습니다.

<br>

### **6.6. 생성 과정**

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex4/ex4_reverse.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 윗줄은 $$ \mathbf{x}_t $$, 아랫줄은 $$ \hat{\mathbf{x}}_0 $$ 입니다. 1장에서 말한 대로 $$ t = 1000 $$ 의 $$ \hat{\mathbf{x}}_0 $$ 는 이 조건에서의 평균 장면, 즉 regression 결과와 비슷한 흐릿한 영상입니다. 1편 예제 1에서는 이 자리에 데이터셋 전체의 평균 장면이 나왔던 것과 비교해 보면, 조건이 처음부터 큰 배치를 정해 준다는 것을 볼 수 있습니다. 이후 step에서 차, 건물의 구체적인 모양이 하나의 답으로 정해집니다.

<br>

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex4/ex4_training.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 학습 중 검증 KID와 mIoU입니다. 45,000 iteration의 EMA 가중치가 검증 KID 기준으로 선택되었습니다.

<br>

- 예제 4에서 확인한 것을 정리합니다.
    - concatenation만으로도 segmentation 조건을 충분히 따르는 생성(C2 0.81, C3 3.04)이 됩니다.
    - regression은 조건이 정하지 못한 부분을 평균 내어 흐려지고(KID 1.77), diffusion은 그 부분을 표본마다 다르게, 선명하게 채웁니다(KID 0.041).
    - CFG는 미리 적은 기대대로 동작했고, 이 예제에서는 $$ w = 1 $$ (guidance 없음)이 사실성 기준으로 가장 좋았습니다.

<br>

## **7. 예제 5 : 전방 카메라 영상 → 3D 컬러 볼륨**

<br>

- 이 시리즈의 목표에 가장 가까운 예제입니다. **전방 카메라 영상 한 장과 그 카메라의 캘리브레이션**을 조건으로, [1편 예제 3](https://gaussian37.io/dl-concept-diffusion/#14-예제-3--3d-노이즈--3d-컬러-볼륨-1)과 같은 격자($$ 24 \times 88 \times 64 $$)의 3D 컬러 볼륨을 생성합니다.
- 정답은 1편 예제 3에서 만든 볼륨, 즉 **스테레오 disparity로 만든 3D**입니다. 스테레오가 본 표면만 있으므로 가려진 곳은 정답에도 없습니다. 입력은 그 중 왼쪽 카메라 영상 한 장뿐이므로, 모델은 단안 영상에서 깊이를 추정하면서 동시에 3D 구조와 색을 만들어야 합니다.
- 데이터 분할은 예제 3과 같습니다(학습 22,972 / 검증 500 / 테스트 500, 도시 분리).

<br>

### **7.1. 왜 이 문제에 생성 모델인가**

<br>

- [1편 1.2절](https://gaussian37.io/dl-concept-diffusion/#12-실제로는-posterior를-쓴다)에서 본 이유가 이 예제에 모두 해당합니다.
    - 단안 영상은 깊이를 직접 재지 못하므로, 같은 영상과 맞는 3D가 여러 개입니다.
    - 차 뒤, 건물 뒤처럼 가려진 곳은 영상에 없습니다.
    - 20 m 너머의 물체는 영상에서 몇 픽셀로만 보입니다.
- 따라서 regression은 가능한 3D들의 평균, 즉 **두께가 있는 흐릿한 3D**를 낼 것으로 예상하고, 생성 모델은 그 중 하나를 선명하게 뽑으면서 표본끼리의 차이로 "어디가 불확실한 지" 를 알려 줄 것으로 기대합니다.

<br>

### **7.2. 영상을 3D 격자로 올리기**

<br>

- 조건(영상)과 생성 대상(3D 격자)은 공간 구조가 다르므로 예제 4처럼 바로 이어 붙일 수 없습니다. 먼저 영상의 특징을 **3D 격자의 각 voxel 위치로 옮깁니다.**
    - 영상($$ 512 \times 256 $$)을 ImageNet으로 학습한 ResNet18의 앞부분에 통과시키고, 세 해상도의 특징을 합쳐 1/4 해상도의 특징 지도(64채널 → 16채널)를 만듭니다.
    - 각 voxel의 중심 $$ \mathbf{X} $$ (차량 좌표)를 **그 영상의 캘리브레이션**으로 영상에 투영합니다.

<br>

- $$ \lambda \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \mathbf{K} \left( \mathbf{R} \mathbf{X} + \mathbf{t} \right) \tag{7.1} $$

<br>

- $$ \mathbf{R}, \mathbf{t} $$ 는 차량 좌표의 점을 카메라 기준 좌표로 옮기는 회전과 이동이고, $$ \mathbf{K} $$ 는 초점거리 같은 카메라 고유의 값으로 그 점을 픽셀 위치로 바꾸는 행렬입니다. $$ (u, v) $$ 가 영상에서의 픽셀 위치, $$ \lambda $$ 는 카메라에서 점까지의 깊이입니다. 우변을 계산해 얻은 세 숫자를 마지막 값 $$ \lambda $$ 로 나누면 $$ (u, v) $$ 가 됩니다. "이 칸은 영상의 어느 픽셀에 보이는가" 를 계산하는 식입니다.

<br>

- 투영된 위치 $$ (u, v) $$ 에서 특징을 bilinear 보간으로 읽어 그 voxel의 특징으로 씁니다. 화각 밖이거나 카메라 뒤에 있는 voxel은 0입니다. 캘리브레이션마다 이 대응표(LUT)를 미리 계산해 두면 `grid_sample` 한 번으로 끝납니다.
    - 같은 광선 위에 있는 voxel들은 모두 같은 특징을 받습니다. **어느 깊이에 물체가 있는 지는 뒤의 네트워크가 정해야 합니다.** 단안 영상의 깊이 모호성이 이 구조에 그대로 들어 있는 셈입니다.
- 높이 24층 × 16채널의 특징, voxel이 화각 안에 있는 지를 나타내는 마스크 24채널, 격자 좌표 2채널을 합쳐 $$ 1 \times 1 $$ convolution으로 128채널의 조건 특징 $$ 88 \times 64 $$ 를 만듭니다.
- 1편 예제 3에서는 영상마다 지면 평면을 맞춰 높이를 보정했지만, 추론할 때는 지면을 알 수 없으므로 여기에서는 보정 없이 차량 좌표 그대로 투영합니다.

<br>

### **7.3. 세 모델과 통과 기준**

<br>

- 같은 조건 네트워크, 같은 U-Net(기본 채널 96, 약 39M)으로 세 모델을 학습합니다.
    - `reg` : 노이즈 없이 한 번에 3D를 맞히는 regression (기준선)
    - `v_cos` : diffusion (v-prediction + cosine)
    - `fm_rf` : flow matching. 이 결과는 [3편](https://gaussian37.io/dl-concept-diffusion3/)에서 다룹니다.
- IoU는 **지면에서 0.2 m 이상의 voxel**만으로 계산합니다. 지면 voxel은 수가 많고 맞히기 쉬워서 전체 IoU에 넣으면 물체를 맞혔는 지가 가려지기 때문입니다. 이후 "IoU" 는 모두 이 값입니다.
- 장면마다 서로 다른 시작 노이즈로 8개 표본을 뽑고, 기준은 다음과 같이 정했습니다.

<br>

| 기준 | 내용 | 값 |
| --- | --- | --- |
| C1 조건 사용 | IoU(자기 영상) / IoU(다른 장면의 영상), 표본 1개 | $$ \geq 1.5 $$ |
| C2 정확도 | IoU(8개 표본의 다수결) / IoU(regression) | $$ \geq 0.9 $$ |
| C3 사실성 | front render KID (DDPM 1000 step) | $$ \leq 0.10 $$ 이고 regression보다 낮을 것 |
| C4 불확실도 | 표본 간 불일치 수준과 다수결 오차율의 순위 상관(Spearman) | $$ \geq 0.8 $$ |

<br>

- C2에서 표본 하나 대신 다수결을 쓰는 이유가 있습니다. 표본 하나는 posterior의 한 가능성이므로, 불확실한 곳에서는 정답과 다른 선택을 하는 것이 당연하고 IoU에서 손해를 봅니다. 8개 표본에서 절반 이상이 점유라고 한 voxel을 모으면 posterior의 가장 그럴 듯한 답에 가까워지므로, 이것을 regression과 비교합니다.
- C4의 불일치 수준은 voxel마다 "8개 중 점유라고 한 표본 수" 와 "비어 있다고 한 표본 수" 중 작은 값(0~4)입니다. 0이면 8개가 모두 같은 답이고, 4면 반반으로 갈린 것입니다. 수준이 높을수록 다수결이 틀리는 비율이 높아야 표본 간 차이를 불확실도로 쓸 수 있습니다.

<br>

### **7.4. 첫 시도 : 실패**

<br>

- 처음 설계(v1)는 예제 4처럼 조건 특징을 **U-Net 입력에만 이어 붙였습니다.** 생성 모델은 100,000 iteration, ResNet18은 다른 층과 같은 학습률로 함께 학습했습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex5/ex5_v1_training.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

| 모델 (v1) | IoU 표본 1개 | IoU 다수결 | C1 조건 사용 | C2 정확도 | C3 KID | 판정 |
| --- | --- | --- | --- | --- | --- | --- |
| regression | 0.135 | - | - | - | 0.300 | - |
| `v_cos` | 0.064 | 0.044 | 4.77 | 0.32 | 0.617 | 미달 |
| `fm_rf` | 0.080 | 0.074 | 4.66 | 0.55 | 0.160 | 미달 |

<br>

- 두 가지 문제가 있었습니다.
    - **학습이 무너졌습니다.** `v_cos` 는 약 37,000 iteration에서 loss가 0.025에서 0.5 근처로 튀어 오른 뒤 회복하지 못했고, 검증 IoU도 0.01로 떨어졌습니다. 위 표의 `v_cos` 는 무너지기 전 35,000 iteration의 가중치로 평가한 것입니다.
    - **조건을 충분히 쓰지 못했습니다.** 무너지지 않은 `fm_rf` 도 IoU가 regression의 절반 수준이었습니다. C1이 4.7이므로 조건을 쓰기는 하지만, 같은 영상 특징으로 regression이 맞히는 것의 절반만 맞혔습니다.

<br>

### **7.5. 고친 점**

<br>

- 원인 후보마다 한 가지씩, 다섯 가지를 바꿨습니다. **통과 기준은 바꾸지 않았습니다.** 다만 v1의 테스트 결과를 본 뒤에 설계를 바꾼 것이므로, v2의 결과는 "두 번째 시도에서 통과했다" 로 읽어야 합니다.

<br>

| 문제 | 바꾼 점 |
| --- | --- |
| 학습 붕괴 | 사전 학습된 ResNet18의 학습률을 0.1배로 낮추고 BatchNorm 통계와 파라미터를 고정. 최근 500 iteration의 평균 loss가 최저 구간의 3배를 넘으면 마지막 저장 시점으로 되돌리고 학습률을 절반으로 |
| 조건이 약함 | 조건 특징을 U-Net 입력뿐 아니라 **모든 해상도의 모든 Residual Block에 더함**(2장의 세 번째 방법). 더하는 층은 0으로 초기화해서 처음에는 원래 U-Net과 같게 시작 |
| 조건이 약함 | 영상에서 올리는 특징을 8 → 16채널로 늘리고, voxel이 화각 안인 지를 알려 주는 마스크를 추가 |
| 조건 encoder가 처음부터 학습됨 | 먼저 학습한 regression 모델의 조건 encoder에서 시작 |
| 조건 따르기 조절 | CFG 추가(학습 중 10% 조건 지움). $$ w \in \{1, 1.5, 2, 3\} $$ 중 **검증 IoU**가 가장 높은 값을 쓰기로 미리 정함 |

<br>

- 생성 모델은 120,000 iteration 학습했습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex5/ex5_training.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- v2에서는 `v_cos` 의 loss에 30,000, 47,000 iteration 근처에서 짧은 튐이 있었지만 무너지지 않았고, 검증 IoU는 끝까지 오릅니다. 검증 IoU가 가장 높은 115,000 iteration의 가중치를 썼습니다.

<br>

### **7.6. v2 결과 (diffusion)**

<br>

| 모델 | IoU 표본 1개 | IoU 다수결 | 색 오차 (0~255) | 밀도 비 | KID front |
| --- | --- | --- | --- | --- | --- |
| regression | 0.134 | - | 11.0 | 0.87 | 0.296 |
| `v_cos` ($$ w = 3 $$) | 0.122 | 0.142 | 12.2 | 1.09 | 0.149 |

<br>

| 기준 | `v_cos` 결과 | 기준값 | 판정 |
| --- | --- | --- | --- |
| C1 조건 사용 (0.122 / 0.017) | 7.15 | $$ \geq 1.5 $$ | 통과 |
| C2 정확도 (0.142 / 0.134) | 1.06 | $$ \geq 0.9 $$ | 통과 |
| C3 사실성 (KID) | 0.149 (regression 0.296) | $$ \leq 0.10 $$ | **미달** |
| C4 불확실도 (Spearman) | 1.00 | $$ \geq 0.8 $$ | 통과 |

<br>

- IoU, 불확실도 분석은 DDIM 50 step, KID는 DDPM 1000 step입니다. `KID front` 는 생성한 3D를 차량 카메라 위치에서 본 영상으로 그려서 잰 KID이고, 밀도 비는 물체가 있다고 한 voxel 수를 정답의 voxel 수로 나눈 값으로 1에 가까울수록 좋습니다. 색 오차는 정답과 예측이 모두 점유인 voxel의 평균 RGB 차이입니다.
- **diffusion(`v_cos`)은 네 기준 중 사실성(C3) 하나를 통과하지 못했습니다.** 조건을 강하게 쓰고(C1 7.15, v1의 4.77에서 크게 오름), 다수결로는 regression보다 정확하며(C2 1.06), 표본 간 차이가 오차와 정확히 같은 순서로 움직입니다(C4). 하지만 렌더링한 영상이 실제와 충분히 비슷하지 않았습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex5/ex5_front.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 테스트 장면 앞에서부터 6개를 차량 카메라 위치에서 렌더링한 결과입니다. 왼쪽부터 입력 영상, 정답, regression, `v_cos` 표본 3개입니다.
- regression은 예상대로 물체가 흐릿한 덩어리이고 색이 회색으로 평균 납니다. `v_cos` 표본은 흰 차, 횡단보도 같은 구조가 더 또렷하지만, 물체 표면에 색이 다른 voxel이 얼룩처럼 섞이고 맨 아랫줄(가장 가까운 지면)에 색 띠가 생깁니다. KID가 기준을 넘은 이유로 보이는 부분입니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex5/ex5_chase.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- 차량 뒤 위쪽에서 본 결과입니다. 3D로 보면 regression의 특징이 더 분명합니다. 물체가 광선 방향으로 늘어진 두꺼운 벽처럼 보이는데, 깊이가 불확실한 곳에서 여러 깊이의 평균을 낸 결과입니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex5/ex5_condition.png" alt="Drawing" style="width: 1000px;"/></center>
<br>

- C1을 그림으로 본 것입니다. 오른쪽 끝은 **다른 장면의 영상**을 조건으로 넣었을 때의 생성 결과이며, 물체의 위치가 정답과 전혀 맞지 않습니다. 조건을 실제로 쓰고 있다는 뜻입니다.

<br>

### **7.7. 거리별 정확도와 불확실도**

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex5/ex5_iou_by_distance.png" alt="Drawing" style="width: 900px;"/></center>
<br>

| 거리 | regression | `v_cos` 표본 1개 | `v_cos` 다수결 |
| --- | --- | --- | --- |
| 8~12 m | 0.312 | 0.274 | 0.315 |
| 12~16 m | 0.206 | 0.181 | 0.205 |
| 16~20 m | 0.140 | 0.135 | 0.152 |
| 20~30 m | 0.064 | 0.075 | 0.085 |

<br>

- 그림의 `fm_rf` 막대는 3편에서 설명합니다.
- 가까운 곳(8~16 m)에서는 표본 하나가 regression보다 낮고, 다수결은 regression과 같은 수준입니다. 먼 곳(16 m 이상)에서는 표본 하나도 regression보다 높고, 다수결은 20~30 m에서 0.064 → 0.085로 regression보다 33% 높습니다.
- 먼 곳은 영상에 몇 픽셀로만 보여서 가능한 답이 여러 개인 영역입니다. regression은 그런 곳에서 점유 확률이 0.5를 넘지 못하는 voxel을 비워 버리는 경향이 있고(밀도 비 0.87), 생성 모델은 물체를 하나의 위치에 선명하게 놓습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex5/ex5_uncertainty.png" alt="Drawing" style="width: 900px;"/></center>
<br>

| 불일치 수준 (8개 중 소수 의견의 수) | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| 다수결의 오차율 | 0.008 | 0.140 | 0.266 | 0.386 | 0.728 |

<br>

- 8개 표본이 모두 같은 답을 낸 voxel은 다수결이 0.8%만 틀렸고, 4 대 4로 갈린 voxel은 72.8%가 틀렸습니다. 수준이 오를수록 오차율이 단조롭게 오르므로 순위 상관이 1.00입니다. **표본끼리 다른 곳이 곧 틀리기 쉬운 곳**이라는 뜻이며, 생성 모델의 표본 차이를 불확실도로 쓸 수 있다는 근거입니다.
- 오른쪽 그래프는 거리별 불일치 voxel의 비율입니다. 8 m에서 약 1%이던 것이 20 m 이후 약 8%로 늘어납니다. 멀수록 불확실하다는 직관과 맞습니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex5/ex5_top_uncertainty.png" alt="Drawing" style="width: 700px;"/></center>
<br>

- 위에서 본 결과와 표본 간 불일치(오른쪽, 밝은 색)입니다. 불일치는 먼 곳과 물체의 뒤쪽 경계, 화각의 가장자리에 모입니다. 반면 가까운 도로는 표본이 거의 모두 같습니다. regression의 top render는 차선과 횡단보도가 광선 방향으로 번진 모습입니다.

<br>

### **7.8. guidance 강도와 샘플링 step**

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex5/ex5_guidance.png" alt="Drawing" style="width: 900px;"/></center>
<br>

- 예제 4와 달리 여기에서는 $$ w $$ 를 키울수록 IoU가 오릅니다(`v_cos` 0.110 → 0.122). 검증 IoU 기준으로 $$ w = 3 $$ 이 선택되었고, KID는 $$ w $$ 에 따라 0.19~0.22 사이에서 크게 변하지 않았습니다. 그림의 `fm_rf` 곡선은 3편에서 설명합니다.

<br>
<center><img src="../assets/img/dl/concept/diffusion/ex5/ex5_steps.png" alt="Drawing" style="width: 900px;"/></center>
<br>

| `v_cos` 샘플러 | KID front | IoU 표본 1개 | 장면당 시간 |
| --- | --- | --- | --- |
| DDPM 1000 | 0.149 | 0.116 | 1.07 s |
| DDIM 100 | 0.200 | 0.122 | 0.11 s |
| DDIM 50 | 0.200 | 0.122 | 0.057 s |
| DDIM 20 | 0.205 | 0.124 | 0.025 s |
| DDIM 10 | 0.224 | 0.128 | 0.014 s |

<br>

- step 수를 늘려도 KID가 0.149 아래로 내려가지 않습니다. 샘플러를 바꿔서 해결될 문제가 아니라는 뜻입니다.
- step이 적을수록 IoU가 조금 오르는 것은, 적은 step의 결정론적 샘플이 평균에 가까운(덜 과감한) 3D를 만들고 IoU가 그런 답에 유리하기 때문으로 보입니다.

<br>

### **7.9. 3D로 직접 보기**

<br>

- 아래 뷰어에서 장면과 결과를 골라 돌려 볼 수 있습니다. 마우스 왼쪽 버튼으로 회전, 휠로 확대, 오른쪽 버튼으로 이동합니다. 테스트 장면 앞에서부터 6개이며, `flow matching` 항목은 3편의 결과입니다.

<br>
<center><iframe src="../assets/img/dl/concept/diffusion/viewer/ex5_viewer.html" width="100%" height="560" style="border:0;" loading="lazy"></iframe></center>
<br>

- [뷰어를 새 창에서 열기](../assets/img/dl/concept/diffusion/viewer/ex5_viewer.html)

<br>

### **7.10. 예제 5 정리**

<br>

- 확인된 것은 다음과 같습니다.
    - 영상 특징을 캘리브레이션으로 3D 격자에 올리고 모든 block에 넣으면, 단안 영상 한 장으로 그 장면의 3D를 생성할 수 있습니다(C1 7.15).
    - 8개 표본의 다수결은 regression과 같거나 더 정확하고, 특히 먼 곳에서 더 정확합니다.
    - 표본 간 불일치는 오차를 정확한 순서로 예측합니다.
- 하지만 diffusion(`v_cos`)은 렌더링한 영상의 사실성 기준(C3)을 통과하지 못했고, step을 늘려도 개선되지 않았습니다. 같은 조건에서 학습한 flow matching이 이 기준을 통과하는 지는 3편에서 확인합니다.
- 한계도 분명합니다. 격자가 0.25 m × 0.25 m × 0.1 m이고 전방 22 m, 좌우 16 m만 다룹니다. 격자를 각 축 2배로 늘리는 시도도 했지만, 높이를 채널로 접는 이 표현에서는 채널 수(46층 × 4 = 184)가 U-Net의 폭(96)을 넘으면서 학습이 진행되지 않았습니다. 해상도를 올리는 문제는 4장의 latent 방식으로 360° 예제에서 다시 다룹니다.

<br>

## **8. 정리**

<br>

- 이론 부분을 한 줄씩 정리합니다.
    - 조건부 diffusion은 네트워크 입력에 $$ \mathbf{c} $$ 를 더한 것이 전부이고, forward process와 샘플러는 그대로입니다.
    - 조건은 공간 구조가 같으면 concatenation, 토큰이면 cross-attention으로 넣고, 깊은 네트워크에서는 모든 block에 더하는 방법이 도움이 됩니다.
    - CFG는 posterior의 score를 prior와 likelihood로 나눈 뒤 likelihood 쪽만 $$ w $$ 배 하는 것이며, 조건을 지우는 학습 하나로 구현됩니다. 엄밀한 유도가 아니라 근사입니다.
    - latent diffusion은 오토인코더가 압축한 공간에서 생성하므로 비용이 줄지만, 생성 품질의 상한이 오토인코더의 복원 품질이 됩니다.

<br>

| 예제 | 조건 → 생성 | 판정 | 핵심 수치 |
| --- | --- | --- | --- |
| 예제 4 | segmentation → 영상 $$ 64 \times 128 $$ | 통과, 가설 H1~H4 모두 맞음 | KID 0.041, 조건 일치 0.81, 조건 사용 3.04, regression KID 1.77 |
| 예제 5 (v1) | 영상 → 3D | 미달 | `v_cos` 학습 붕괴, `fm_rf` 정확도 0.55 |
| 예제 5 (v2) | 영상 → 3D | `v_cos` 는 사실성(C3)만 미달 | 조건 사용 7.15, 정확도 1.06, KID 0.149, 불확실도 순위 상관 1.00 |

<br>

- [3편](https://gaussian37.io/dl-concept-diffusion3/)에서는 `flow matching` 을 유도하고, 예제 1과 예제 5를 같은 조건에서 다시 학습한 결과를 diffusion과 비교합니다.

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
