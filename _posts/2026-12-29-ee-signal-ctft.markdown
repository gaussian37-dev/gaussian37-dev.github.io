---
layout: post
title: 연속 시간 푸리에 변환 (Continuous-Time Fourier Transform)
date: 2026-12-29 00:04:00
img: ee/signal/ctft/0.png
categories: [ee-signal] 
tags: [신호와 시스템, 푸리에 변환, fourier transform, CTFT, 스펙트럼, 컨볼루션, 변조, 쌍대성, 파스발 정리, 주파수 응답, sinc] # add tag
summary: 푸리에 급수의 주기를 무한대로 보내 푸리에 변환을 유도하고, 대표적인 변환 쌍과 성질, 컨볼루션과 곱셈의 관계, 미분방정식을 대수로 푸는 방법을 정리합니다.
description: 푸리에 급수의 주기를 무한대로 보내 푸리에 변환을 유도하고, 대표적인 변환 쌍과 성질, 컨볼루션과 곱셈의 관계, 미분방정식을 대수로 푸는 방법을 정리합니다.
---

<style>.wrap-content th, .wrap-content td { overflow-wrap: normal; word-break: keep-all; }</style>

<br>

[Signal and System 목차](https://gaussian37.io/ee-signal-table/)

<br>

- 참조 : Signals and Systems 2nd Edition (Alan V. Oppenheim, Alan S. Willsky)
- 사전 지식 : [선형 시불변 시스템](https://gaussian37.io/ee-signal-lti_system/), [주기 신호의 푸리에 급수 표현](https://gaussian37.io/ee-signal-fourier_series/)

<br>

- [이전 글](https://gaussian37.io/ee-signal-fourier_series/)에서는 주기 신호를 고조파의 합으로 나누었습니다. 하지만 말소리나 카메라 영상처럼 실제로 만나는 신호는 대부분 주기적이지 않습니다.
- 이번 글에서는 주기가 없는 신호를 다루는 `푸리에 변환(Fourier transform)`을 알아보겠습니다. 핵심 아이디어는 한 문장입니다. **주기가 없는 신호는 주기가 무한대인 신호입니다.**

<br>

- 이 문장이 무슨 뜻인지 먼저 생각해 보겠습니다. 문을 한 번 "쾅" 하고 닫는 소리는 다시 반복되지 않습니다. 하지만 "100년에 한 번씩 반복되는 소리"라고 생각해도 지금 듣는 사람에게는 아무런 차이가 없습니다. 주기를 100년, 1000년으로 점점 늘려서 무한대로 보내면 정말로 한 번만 나는 소리가 됩니다. 그러므로 이미 알고 있는 푸리에 급수의 식에서 주기만 끝없이 키우면 새로운 도구를 얻을 수 있습니다.
- 주파수로 나누어 보는 것이 왜 필요한지도 다시 떠올려 보겠습니다. 앞의 글에서 정현파는 LTI 시스템을 지나도 모양이 바뀌지 않고 크기와 위상만 바뀐다는 것을 배웠습니다. 주기가 없는 신호도 정현파로 나눌 수 있다면, 복잡한 컨볼루션이 이번에도 곱셈으로 바뀔 것입니다. 실제로 그렇게 됩니다. 이것이 이 글의 가장 중요한 결론입니다.

<br>

- 세 번에 나누어 읽는 것을 추천합니다. 첫 번째는 변환의 유도와 대표적인 신호까지, 두 번째는 주기 신호와 성질, 세 번째는 컨볼루션과 미분방정식입니다. 식이 많지만 대부분은 **지수 함수의 적분 하나**를 반복해서 사용하는 것입니다.

<br>

| 기호 | 읽는 법 | 이 글에서의 뜻 |
|:---:|---|---|
| $$ \omega $$ | 오메가 | 각주파수. 단위는 rad/s이며 $$ \omega = 2\pi f $$ |
| $$ X(j\omega) $$ | 엑스 제이 오메가 | 신호 $$ x(t) $$ 의 푸리에 변환 (스펙트럼) |
| $$ \tilde{x}(t) $$ | 엑스 틸드 | $$ x(t) $$ 를 주기적으로 반복한 신호 |
| $$ \leftrightarrow $$ | 대응 | 시간 신호와 스펙트럼이 짝을 이룬다는 표시 |
| $$ * $$ | 컨볼루션 | 곱셈이 아닌 컨볼루션 연산 |
| $$ X^{*} $$ | 엑스 켤레 | 위첨자로 쓰면 복소수의 켤레 |
| $$ \text{Re}\{\cdot\}, \ \text{Im}\{\cdot\} $$ | 실수부, 허수부 | 복소수의 실수부와 허수부 |

<br>

- 계산에 필요한 도구는 세 가지입니다. 막힐 때마다 여기로 돌아와서 확인하시기 바랍니다.
- **① 지수 함수의 적분** : $$ c $$ 가 복소수여도 똑같이 계산합니다. 실수부가 양수이면 $$ t \to \infty $$ 에서 $$ e^{-ct} $$ 의 크기가 0으로 줄어들기 때문에 위쪽 끝의 값은 0입니다.

<br>

- $$ \int_{0}^{\infty} e^{-ct} \, dt = \left[ -\frac{e^{-ct}}{c} \right]_{0}^{\infty} = 0 - \left( -\frac{1}{c} \right) = \frac{1}{c}, \qquad \text{Re}\{c\} \gt 0 \tag{1} $$

<br>

- **② 오일러 공식** : $$ e^{j\theta} - e^{-j\theta} = 2j\sin{\theta} $$ , $$ e^{j\theta} + e^{-j\theta} = 2\cos{\theta} $$ 입니다.
- **③ 임펄스의 표본 추출 성질** : $$ \int_{-\infty}^{\infty} f(t) \, \delta(t - t_{0}) \, dt = f(t_{0}) $$ 입니다. 적분 안에 임펄스가 있으면 임펄스가 있는 위치의 값만 읽으면 됩니다.

<br>

## **목차**

<br>

- ### [푸리에 급수에서 푸리에 변환으로](#푸리에-급수에서-푸리에-변환으로-1)
- ### [대표적인 신호의 푸리에 변환](#대표적인-신호의-푸리에-변환-1)
- ### [주기 신호의 푸리에 변환](#주기-신호의-푸리에-변환-1)
- ### [푸리에 변환의 성질](#푸리에-변환의-성질-1)
- ### [컨볼루션과 곱셈](#컨볼루션과-곱셈-1)
- ### [정리표](#정리표-1)
- ### [미분방정식으로 표현된 시스템](#미분방정식으로-표현된-시스템-1)
- ### [변환을 구하는 순서](#변환을-구하는-순서-1)
- ### [자주 하는 실수](#자주-하는-실수-1)
- ### [자주 묻는 질문](#자주-묻는-질문-1)
- ### [정리](#정리-1)
- ### [확인 문제](#확인-문제-1)

<br>

## **푸리에 급수에서 푸리에 변환으로**

<br>

#### **주기를 무한대로 보내기**

<br>

- 앞의 글에서 구한 사각파의 계수를 다시 보겠습니다. 폭이 $$ 2T_{1} $$ 이고 주기가 $$ T $$ 이면 $$ a_{k} = \frac{2\sin{(k\omega_{0}T_{1})}}{k\omega_{0}T} $$ 였습니다. 양변에 $$ T $$ 를 곱하면 다음과 같습니다.

<br>

- $$ T a_{k} = \left. \frac{2\sin{(\omega T_{1})}}{\omega} \right\vert _{\omega = k\omega_{0}} \tag{2} $$

<br>

- &#8203;$$ T $$ 를 곱하는 이유는 주기를 늘리면 계수가 모두 0으로 줄어들기 때문입니다. 같은 펄스를 더 긴 시간으로 나누어 평균하면 값이 작아지는 것은 당연합니다. $$ T $$ 를 곱해서 이 효과를 없애야 변하지 않는 모양을 볼 수 있습니다.
- &#8203;$$ \frac{2\sin{(\omega T_{1})}}{\omega} $$ 는 $$ T $$ 와 관계없는 곡선이고, $$ T a_{k} $$ 는 이 곡선을 $$ \omega_{0} = 2\pi/T $$ 간격으로 읽은 값입니다. $$ T $$ 를 키우면 간격이 좁아지면서 계수들이 곡선을 빈틈없이 채웁니다. 다른 신호에서도 마찬가지입니다.
- &#8203;$$ T_{1} = 1 $$ 로 놓고 숫자로 확인해 보겠습니다. $$ T = 4 $$ 이면 간격이 $$ \frac{\pi}{2} = 1.57 $$ 이고, $$ T = 16 $$ 이면 $$ \frac{\pi}{8} = 0.39 $$ , $$ T = 100 $$ 이면 $$ 0.063 $$ 입니다. $$ \omega = \frac{\pi}{2} $$ 에서의 값을 보면 $$ T = 4 $$ 에서는 $$ k = 1 $$ , $$ T = 16 $$ 에서는 $$ k = 4 $$ 로 번호만 달라지고 $$ Ta_{k} $$ 의 값은 모두 $$ \frac{2\sin{(\pi/2)}}{\pi/2} = 1.273 $$ 으로 같습니다. **주기를 바꾸어도 곡선은 그대로이고, 곡선 위에서 읽는 점의 개수만 늘어납니다.**

<br>
<center><iframe src="../assets/img/ee/signal/ctft/01_limit.html" title="주기를 무한대로 보내면 급수가 변환이 됩니다" width="100%" height="400" style="border:0" loading="lazy"></iframe></center>
<br>

- **실험해 보기** : 다음 순서로 움직여 보시기 바랍니다.
    - ① $$ T = 4 $$ 에서 시작하여 계수의 막대가 몇 개 보이는지 세어 보세요. $$ T $$ 를 두 배로 늘리면 막대의 수도 약 두 배가 됩니다.
    - ② 막대의 끝을 이은 곡선은 $$ T $$ 를 바꾸어도 움직이지 않습니다. 이 곡선이 $$ X(j\omega) $$ 입니다.
    - ③ $$ T $$ 를 끝까지 늘리면 시간 그래프에는 펄스가 하나만 남고, 주파수 그래프의 막대는 곡선을 가득 채웁니다.

<br>

- 이를 일반적인 신호로 유도해 보겠습니다. $$ x(t) $$ 는 $$ \vert t\vert \gt T_{1} $$ 에서 0인 신호이고, $$ \tilde{x}(t) $$ 는 $$ x(t) $$ 를 주기 $$ T $$ 마다 반복한 신호입니다. $$ \tilde{x}(t) $$ 는 주기 신호이므로 푸리에 급수로 쓸 수 있습니다.

<br>

- $$ \tilde{x}(t) = \sum_{k=-\infty}^{\infty} a_{k} \, e^{jk\omega_{0}t}, \qquad a_{k} = \frac{1}{T} \int_{-T/2}^{T/2} \tilde{x}(t) \, e^{-jk\omega_{0}t} \, dt \tag{3} $$

<br>

- 한 주기 안에서는 $$ \tilde{x}(t) = x(t) $$ 이고, 그 밖에서는 $$ x(t) = 0 $$ 이므로 적분 구간을 무한대로 넓혀도 값이 같습니다.

<br>

- $$ a_{k} = \frac{1}{T} \int_{-\infty}^{\infty} x(t) \, e^{-jk\omega_{0}t} \, dt = \frac{1}{T} X(jk\omega_{0}), \qquad X(j\omega) = \int_{-\infty}^{\infty} x(t) \, e^{-j\omega t} \, dt \tag{4} $$

<br>

- 여기에서 새로 정의한 $$ X(j\omega) $$ 가 바로 앞에서 본 "변하지 않는 곡선"입니다. 계수 $$ a_{k} $$ 는 이 곡선을 $$ k\omega_{0} $$ 에서 읽어 $$ T $$ 로 나눈 값입니다.
- 이것을 합성 식에 다시 넣고 $$ \frac{1}{T} = \frac{\omega_{0}}{2\pi} $$ 를 이용합니다.

<br>

- $$ \tilde{x}(t) = \sum_{k=-\infty}^{\infty} \frac{1}{T} X(jk\omega_{0}) \, e^{jk\omega_{0}t} = \frac{1}{2\pi} \sum_{k=-\infty}^{\infty} X(jk\omega_{0}) \, e^{jk\omega_{0}t} \, \omega_{0} \tag{5} $$

<br>

- 마지막 식의 각 항은 높이가 $$ X(jk\omega_{0}) e^{jk\omega_{0}t} $$ 이고 폭이 $$ \omega_{0} $$ 인 직사각형의 넓이입니다. $$ T \to \infty $$ 이면 폭 $$ \omega_{0} \to 0 $$ 이므로 직사각형의 합은 적분이 되고, 동시에 반복된 신호들은 무한히 멀어져서 $$ \tilde{x}(t) \to x(t) $$ 가 됩니다.
- 고등학교에서 배운 구분구적법과 똑같은 과정입니다. 곡선 아래의 넓이를 얇은 직사각형으로 나누어 더하고, 폭을 0으로 보내면 적분이 됩니다. 푸리에 급수의 합 기호 $$ \sum $$ 이 적분 기호 $$ \int $$ 로, 간격 $$ \omega_{0} $$ 가 $$ d\omega $$ 로 바뀝니다.
- **숫자로 확인** : $$ x(t) = e^{-\vert t\vert } $$ 의 변환은 뒤에서 구하듯이 $$ \frac{2}{1 + \omega^{2}} $$ 입니다. $$ t = 0 $$ 에서 원래 값은 1입니다. 직사각형의 합 $$ \frac{1}{2\pi}\sum_{k} \frac{2}{1 + (k\omega_{0})^{2}} \omega_{0} $$ 를 계산해 보면 간격에 따라 다음과 같습니다.

<br>

| 주기 $$ T $$ | $$ 2 $$ | $$ 4 $$ | $$ 8 $$ | $$ 16 $$ |
|---|:---:|:---:|:---:|:---:|
| 간격 $$ \omega_{0} $$ | $$ 3.14 $$ | $$ 1.57 $$ | $$ 0.79 $$ | $$ 0.39 $$ |
| 직사각형의 합 | $$ 1.313 $$ | $$ 1.037 $$ | $$ 1.001 $$ | $$ 1.000 $$ |

<br>

- &#8203;$$ T $$ 가 작을 때 1보다 큰 이유는 옆 주기에서 반복된 신호의 꼬리가 $$ t = 0 $$ 까지 넘어와 더해졌기 때문입니다. 주기를 늘리면 이웃이 멀어져서 정확히 1이 됩니다.

<br>

#### **푸리에 변환 쌍**

<br>

- 정리하면 다음의 두 식을 얻습니다. 아래는 `푸리에 변환` (분석), 위는 `역 푸리에 변환` (합성)입니다.

<br>

- $$ x(t) = \frac{1}{2\pi} \int_{-\infty}^{\infty} X(j\omega) \, e^{j\omega t} \, d\omega \tag{6} $$

- $$ X(j\omega) = \int_{-\infty}^{\infty} x(t) \, e^{-j\omega t} \, dt \tag{7} $$

<br>

- 두 신호가 변환 관계에 있다는 것을 $$ x(t) \leftrightarrow X(j\omega) $$ 로 표시합니다. $$ X(j\omega) $$ 를 `스펙트럼(spectrum)`이라고 합니다.

<br>

| 구분 | 푸리에 급수 | 푸리에 변환 |
|---|---|---|
| 대상 | 주기 신호 | 주기가 없는 신호 |
| 사용하는 주파수 | $$ k\omega_{0} $$ 만 (띄엄띄엄) | 모든 $$ \omega $$ (연속) |
| 주파수 성분 | 계수 $$ a_{k} $$ (크기) | $$ X(j\omega) $$ (밀도) |
| 합치는 방법 | 합 $$ \sum $$ | 적분 $$ \int $$ |

<br>

- &#8203;$$ X(j\omega) $$ 는 크기가 아니라 **밀도**입니다. 정확히 한 주파수의 성분은 무한히 작고, $$ \omega $$ 부터 $$ \omega + d\omega $$ 사이에 $$ \frac{1}{2\pi} X(j\omega) d\omega $$ 만큼 들어 있습니다. 막대의 특정 지점의 질량은 0이지만 밀도는 있는 것과 같습니다.
- 밀도라는 말이 낯설다면 키의 분포를 생각해 보시기 바랍니다. 키가 정확히 $$ 170.0000\cdots $$ cm인 사람은 한 명도 없지만, 170 cm와 171 cm **사이**인 사람은 있습니다. 그래서 "1 cm당 몇 명"으로 나타냅니다. 주기가 없는 신호의 주파수 성분도 마찬가지입니다. 막대 대신 매끄러운 곡선을 그리고, 어떤 구간의 넓이를 구해야 실제로 들어 있는 양이 됩니다.
- &#8203;$$ \frac{1}{2\pi} $$ 가 붙는 이유도 여기에서 나왔습니다. $$ \frac{1}{T} = \frac{\omega_{0}}{2\pi} $$ 로 바꾸면서 생긴 것입니다. 주파수를 Hz 단위의 $$ f $$ 로 적으면 $$ d\omega = 2\pi \, df $$ 이므로 $$ 2\pi $$ 가 지워져서 $$ x(t) = \int X \, e^{j2\pi ft} \, df $$ 가 됩니다. 책마다 $$ 2\pi $$ 의 위치가 다른 것은 이 때문이며 내용은 같습니다.
- &#8203;$$ X(j\omega) $$ 에 $$ \omega $$ 대신 $$ j\omega $$ 로 쓰는 이유는 앞 글의 $$ H(s) $$ 에 $$ s = j\omega $$ 를 넣은 것과 같다는 것을 나타내기 위해서입니다. 이 표기는 라플라스 변환에서 유용하게 사용됩니다.

<br>

- &#8203;$$ \int_{-\infty}^{\infty} \vert x(t)\vert ^{2} dt \lt \infty $$ , 즉 에너지가 유한한 신호는 푸리에 변환이 있습니다. 푸리에 급수처럼 불연속점에서는 양쪽의 평균으로 수렴합니다. 에너지가 무한한 신호도 임펄스 함수를 허용하면 변환할 수 있으며, 이는 뒤에서 확인하겠습니다.

<br>

| 신호의 종류 | 예 | 변환 방법 |
|---|---|---|
| 짧게 나타났다 사라지는 신호 | 펄스, $$ e^{-t}u(t) $$ | 식 (7)를 그대로 적분 |
| 영원히 계속되지만 커지지는 않는 신호 | 상수, $$ \cos{t} $$ , $$ u(t) $$ | 임펄스를 사용 |
| 끝없이 커지는 신호 | $$ e^{t}u(t) $$ | 푸리에 변환이 없음 (라플라스 변환을 사용) |

<br>

#### **계산하기 전에 알아둘 두 가지 검산 방법**

<br>

- 푸리에 변환을 구한 다음 답이 맞는지 확인하는 간단한 방법이 있습니다. 식 (7)에 $$ \omega = 0 $$ 을, 식 (6)에 $$ t = 0 $$ 을 넣으면 지수가 모두 1이 됩니다.

<br>

- $$ X(j0) = \int_{-\infty}^{\infty} x(t) \, dt, \qquad x(0) = \frac{1}{2\pi} \int_{-\infty}^{\infty} X(j\omega) \, d\omega \tag{8} $$

<br>

- **스펙트럼의 가운데 값은 신호의 넓이이고, 신호의 가운데 값은 스펙트럼의 넓이를 $$ 2\pi $$ 로 나눈 것**입니다. 앞으로 구하는 모든 변환을 첫 번째 식으로 검산해 보겠습니다. 5초면 끝나는 계산으로 부호나 계수의 실수를 대부분 찾을 수 있습니다.

<br>

## **대표적인 신호의 푸리에 변환**

<br>

#### **임펄스와 지연된 임펄스**

<br>

- 도구 ③의 표본 추출 성질을 이용하면 바로 구할 수 있습니다. 첫 번째는 $$ t = 0 $$ 에서 $$ e^{-j\omega t} $$ 의 값인 $$ e^{0} = 1 $$ 을, 두 번째는 $$ t = t_{0} $$ 에서의 값을 읽은 것입니다.

<br>

- $$ \delta(t) \leftrightarrow \int_{-\infty}^{\infty} \delta(t) \, e^{-j\omega t} \, dt = 1, \qquad \delta(t - t_{0}) \leftrightarrow e^{-j\omega t_{0}} \tag{9} $$

<br>

- **임펄스에는 모든 주파수가 똑같이 들어 있습니다.** 그래서 임펄스를 넣어 보면 시스템이 모든 주파수에 어떻게 반응하는지 한 번에 알 수 있습니다.
- 번개가 치면 모든 라디오 채널에서 동시에 "지직" 하는 잡음이 들리는 것도 이 때문입니다. 아주 짧은 순간에 일어난 일에는 낮은 주파수부터 높은 주파수까지 모두 들어 있습니다. 지연된 임펄스도 $$ \vert e^{-j\omega t_{0}}\vert = 1 $$ 이므로 들어 있는 양은 똑같고, 위상만 다릅니다.

<br>

#### **지수 신호**

<br>

- &#8203;$$ x(t) = e^{-at} u(t) $$ ( $$ \text{Re}\{a\} \gt 0 $$ )의 변환입니다. 커피가 식거나 커패시터가 방전되는 것처럼, 갑자기 시작되어 천천히 사라지는 신호의 대표입니다. $$ u(t) $$ 때문에 적분은 0부터 시작하고, 두 지수를 합치면 $$ e^{-(a + j\omega)t} $$ 이므로 도구 ①에 $$ c = a + j\omega $$ 를 넣으면 됩니다. $$ a \gt 0 $$ 이어야 $$ t \to \infty $$ 에서 0이 되어 적분할 수 있습니다.

<br>

- $$ X(j\omega) = \int_{0}^{\infty} e^{-at} e^{-j\omega t} \, dt = \left[ -\frac{e^{-(a + j\omega)t}}{a + j\omega} \right]_{0}^{\infty} = \frac{1}{a + j\omega} \tag{10} $$

<br>

- 결과가 복소수이므로 크기와 위상으로 나누어 봅니다. 분모 $$ a + j\omega $$ 의 크기는 $$ \sqrt{a^{2} + \omega^{2}} $$ , 각도는 $$ \tan^{-1}{(\omega/a)} $$ 입니다.

<br>

- $$ \vert X(j\omega)\vert = \frac{1}{\sqrt{a^{2} + \omega^{2}}}, \qquad \angle X(j\omega) = -\tan^{-1}{\left( \frac{\omega}{a} \right)} \tag{11} $$

<br>

- &#8203;$$ \omega = a $$ 에서 크기는 최댓값 $$ \frac{1}{a} $$ 의 $$ \frac{1}{\sqrt{2}} $$ 배이고 위상은 $$ -\frac{\pi}{4} $$ 입니다.
- &#8203;$$ a = 1 $$ 일 때 몇 개의 값을 계산해 보겠습니다. $$ \omega = 0 $$ 의 값 1은 $$ \int_{0}^{\infty} e^{-t}dt = 1 $$ 로 신호의 넓이와 같습니다.

<br>

| $$ \omega $$ | $$ 0 $$ | $$ 1 $$ | $$ 2 $$ | $$ 5 $$ | $$ 10 $$ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| $$ \vert X(j\omega)\vert $$ | $$ 1 $$ | $$ 0.707 $$ | $$ 0.447 $$ | $$ 0.196 $$ | $$ 0.100 $$ |
| $$ \angle X(j\omega) $$ | $$ 0^{\circ} $$ | $$ -45^{\circ} $$ | $$ -63.4^{\circ} $$ | $$ -78.7^{\circ} $$ | $$ -84.3^{\circ} $$ |

<br>

- 앞의 글에서 RC 저역 통과 필터의 표와 숫자가 똑같다는 것을 알아차렸다면 정확히 이해한 것입니다. RC 필터의 임펄스 응답이 바로 이 신호이기 때문입니다.
- &#8203;$$ a $$ 를 키우면 어떻게 될까요? 시간에서는 더 빨리 사라지는 짧은 신호가 되고, 주파수에서는 크기가 절반 정도로 줄어드는 위치 $$ \omega = a $$ 가 멀어져서 더 넓게 퍼집니다. 짧은 신호가 넓은 주파수를 차지한다는 사실이 여기에서도 보입니다.

<br>

- &#8203;$$ x(t) = t e^{-at} u(t) $$ 는 0에서 천천히 올라갔다가 사라지는 신호입니다. 부분적분 $$ \int u \, dv = uv - \int v \, du $$ 에서 $$ u = t, \ dv = e^{-(a+j\omega)t}dt $$ 로 놓으면 $$ du = dt, \ v = -\frac{e^{-(a+j\omega)t}}{a + j\omega} $$ 입니다. $$ t \to \infty $$ 에서는 $$ t $$ 가 커지는 속도보다 $$ e^{-at} $$ 가 줄어드는 속도가 훨씬 빠르므로 $$ t e^{-at} \to 0 $$ 이고, $$ t = 0 $$ 에서도 0이므로 첫 번째 항은 사라집니다. 남은 적분은 도구 ①입니다.

<br>

- $$ X(j\omega) = \int_{0}^{\infty} t \, e^{-(a+j\omega)t} \, dt = \left[ -\frac{t \, e^{-(a+j\omega)t}}{a + j\omega} \right]_{0}^{\infty} + \frac{1}{a + j\omega} \int_{0}^{\infty} e^{-(a+j\omega)t} \, dt $$

- $$ = 0 + \frac{1}{a + j\omega} \cdot \frac{1}{a + j\omega} = \frac{1}{(a + j\omega)^{2}} \tag{12} $$

<br>

- &#8203;$$ x(t) = e^{-a\vert t\vert } $$ ( $$ a \gt 0 $$ )는 절댓값을 없애기 위해 구간을 나눕니다.
- &#8203;$$ t \lt 0 $$ 이면 $$ \vert t\vert = -t $$ 이므로 $$ e^{-a\vert t\vert } = e^{at} $$ 이고, $$ t \gt 0 $$ 이면 $$ e^{-at} $$ 입니다. 왼쪽 적분은 $$ \int_{-\infty}^{0} e^{(a - j\omega)t}dt = \left[ \frac{e^{(a - j\omega)t}}{a - j\omega} \right]_{-\infty}^{0} = \frac{1}{a - j\omega} $$ 입니다. $$ t \to -\infty $$ 에서 $$ e^{at} \to 0 $$ 이기 때문입니다.

<br>

- $$ X(j\omega) = \int_{-\infty}^{0} e^{at} e^{-j\omega t} \, dt + \int_{0}^{\infty} e^{-at} e^{-j\omega t} \, dt = \frac{1}{a - j\omega} + \frac{1}{a + j\omega} $$

- $$ = \frac{(a + j\omega) + (a - j\omega)}{(a - j\omega)(a + j\omega)} = \frac{2a}{a^{2} + \omega^{2}} \tag{13} $$

<br>

- 좌우 대칭인 실수 신호이므로 변환 결과도 실수입니다.
- 식 (8)로 검산하면 $$ X(j0) = \frac{2}{a} $$ 이고, 신호의 넓이는 오른쪽 절반 $$ \frac{1}{a} $$ 의 두 배이므로 맞습니다. 왼쪽 절반의 변환은 오른쪽 절반의 변환의 켤레이므로 둘을 더하면 허수부가 지워져서 실수가 된다고 이해할 수도 있습니다.

<br>

#### **사각 펄스와 sinc**

<br>

- &#8203;$$ \vert t\vert \lt T_{1} $$ 에서 1이고 나머지는 0인 사각 펄스입니다. 스위치를 잠깐 켰다가 끈 신호라고 생각하면 됩니다. 적분 구간이 $$ -T_{1} $$ 부터 $$ T_{1} $$ 까지로 유한하므로 그대로 적분하고, 도구 ②로 정리합니다. 앞에서 본 곡선이 그대로 나옵니다.

<br>

- $$ X(j\omega) = \int_{-T_{1}}^{T_{1}} e^{-j\omega t} \, dt = \frac{e^{j\omega T_{1}} - e^{-j\omega T_{1}}}{j\omega} = \frac{2\sin{(\omega T_{1})}}{\omega} = 2T_{1} \, \text{sinc}\left( \frac{\omega T_{1}}{\pi} \right) \tag{14} $$

<br>

- &#8203;$$ \text{sinc}(\theta) = \frac{\sin{(\pi\theta)}}{\pi\theta} $$ 이며, $$ \omega = 0 $$ 에서의 값은 펄스의 넓이 $$ 2T_{1} $$ 입니다. $$ \omega = \pm\frac{\pi}{T_{1}} $$ 에서 처음으로 0이 됩니다.
- &#8203;$$ T_{1} = 1 $$ 일 때의 값입니다.

<br>

| $$ \omega $$ | $$ 0 $$ | $$ \frac{\pi}{2} $$ | $$ \pi $$ | $$ \frac{3\pi}{2} $$ | $$ 2\pi $$ | $$ \frac{5\pi}{2} $$ |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| $$ X(j\omega) $$ | $$ 2 $$ | $$ 1.273 $$ | $$ 0 $$ | $$ -0.424 $$ | $$ 0 $$ | $$ 0.255 $$ |

<br>

- 왜 $$ \omega = \pi $$ 에서 정확히 0이 될까요? 주기가 2인 정현파이고 펄스의 폭도 2이므로, 펄스 안에 정확히 한 주기가 들어가서 위쪽 넓이와 아래쪽 넓이가 상쇄됩니다. $$ \omega = 2\pi $$ 에서는 두 주기가 들어갑니다. $$ \omega = \frac{3\pi}{2} $$ 에서는 한 주기 반이 들어가서 반 주기만큼 남는데, 남은 부분이 음수여서 값이 음수입니다. **값이 음수라는 것은 그 주파수의 정현파가 뒤집혀서 들어 있다는 뜻**입니다.

<br>

- 반대로 **주파수에서** $$ \vert \omega\vert \lt W $$ 일 때 1이고 나머지는 0인 신호를 역변환해 보겠습니다.
- 이번에는 식 (6)를 사용합니다. 적분 변수가 $$ \omega $$ 라는 점만 다르고 계산은 똑같습니다.

<br>

- $$ x(t) = \frac{1}{2\pi} \int_{-W}^{W} e^{j\omega t} \, d\omega = \frac{1}{2\pi} \cdot \frac{e^{jWt} - e^{-jWt}}{jt} = \frac{\sin{(Wt)}}{\pi t} = \frac{W}{\pi} \, \text{sinc}\left( \frac{Wt}{\pi} \right) \tag{15} $$

<br>

- 시간의 사각 펄스는 주파수의 sinc가 되고, 주파수의 사각 펄스는 시간의 sinc가 됩니다.
- &#8203;$$ t = 0 $$ 에서의 값은 식 (8)의 두 번째 식으로 바로 구할 수 있습니다. 스펙트럼의 넓이 $$ 2W $$ 를 $$ 2\pi $$ 로 나누어 $$ \frac{W}{\pi} $$ 입니다. $$ W $$ 가 커지면 가운데 peak는 높아지고 폭( $$ \pm\frac{\pi}{W} $$ )은 좁아집니다. $$ W $$ 를 무한대로 보내면 모든 주파수를 똑같이 가진 신호, 즉 임펄스가 됩니다.
- 아래 실험에서 네 가지 신호의 폭을 바꾸어 보면 **시간에서 좁은 신호는 주파수에서 넓다**는 공통점을 찾을 수 있습니다.

<br>
<center><iframe src="../assets/img/ee/signal/ctft/02_pairs.html" title="대표적인 신호와 푸리에 변환" width="100%" height="450" style="border:0" loading="lazy"></iframe></center>
<br>

- **실험해 보기** : 다음 순서로 움직여 보시기 바랍니다.
    - ① $$ e^{-at}u(t) $$ 에서 $$ a $$ 를 키우면 시간 신호는 좁아지고 스펙트럼은 넓어집니다. 네 가지 신호 모두에서 같은 일이 일어나는지 차례로 확인해 보세요.
    - ② 사각 펄스에서 $$ T_{1} = 1 $$ 이면 $$ \omega = \pi $$ 에서 처음 0이 됩니다. $$ T_{1} = 2 $$ 로 늘리면 $$ \frac{\pi}{2} $$ 로 절반이 됩니다.
    - ③ 마지막 sinc 모양에서는 역할이 뒤바뀝니다. $$ W $$ 를 키우면 주파수의 사각형이 넓어지고 시간의 peak가 좁고 높아집니다.

<br>

- 식 (6)는 정현파를 모아서 신호를 만드는 식입니다. 사각 펄스의 스펙트럼을 낮은 주파수부터 조금씩 모으면 어떻게 되는지 확인해 보시기 바랍니다.

<br>
<center><iframe src="../assets/img/ee/signal/ctft/03_partial.html" title="낮은 주파수부터 모아서 신호 복원하기" width="100%" height="425" style="border:0" loading="lazy"></iframe></center>
<br>

- **실험해 보기** : 다음 순서로 움직여 보시기 바랍니다.
    - ① $$ W $$ 를 아주 작게 하면 넓고 완만한 언덕만 보입니다. 신호가 "대략 어디에 있는지"만 알 수 있는 상태입니다.
    - ② $$ W $$ 를 늘리면 옆면이 점점 가팔라집니다. 날카로운 모서리는 높은 주파수가 만든다는 것을 직접 볼 수 있습니다.
    - ③ $$ W $$ 를 끝까지 늘려도 모서리 옆의 튀는 부분은 남습니다. 푸리에 급수에서 본 깁스 현상과 같습니다.

<br>

## **주기 신호의 푸리에 변환**

<br>

- **왜 주기 신호를 다시 다룰까요?** 주기 신호는 끝없이 이어지므로 $$ \int \vert x(t)\vert dt $$ 가 무한대이고, 정의대로 적분하면 답이 나오지 않습니다. 하지만 주기 신호와 주기가 없는 신호가 섞인 경우(정현파를 잠깐 켰다 끄거나, 음악에 전원 잡음이 섞인 경우)를 하나의 방법으로 다루려면 주기 신호의 변환도 있어야 합니다. 임펄스를 사용하면 이 문제가 깔끔하게 해결됩니다. "이 주파수 한 점에 모든 것이 모여 있다"는 말을 식으로 쓴 것이 임펄스이기 때문입니다.

<br>

#### **상수와 정현파**

<br>

- &#8203;$$ x(t) = 1 $$ 은 영원히 계속되어 에너지가 무한하므로 식 (7)로 적분할 수 없습니다. 하지만 상수에 들어 있는 주파수가 무엇인지는 계산하지 않아도 압니다. 전혀 진동하지 않으므로 $$ \omega = 0 $$ 하나뿐입니다. 한 점에만 있으면서 넓이가 있는 함수는 임펄스입니다. 그러므로 거꾸로 생각하여 변환이 $$ 2\pi\delta(\omega - \omega_{0}) $$ 인 신호를 역변환해 보겠습니다. 표본 추출 성질에 의해 $$ \omega = \omega_{0} $$ 에서의 값만 남습니다.

<br>

- $$ x(t) = \frac{1}{2\pi} \int_{-\infty}^{\infty} 2\pi \, \delta(\omega - \omega_{0}) \, e^{j\omega t} \, d\omega = e^{j\omega_{0}t} \tag{16} $$

<br>

- 따라서 다음의 관계를 얻습니다. $$ \omega_{0} = 0 $$ 을 넣으면 상수의 변환입니다.

<br>

- $$ e^{j\omega_{0}t} \leftrightarrow 2\pi \, \delta(\omega - \omega_{0}), \qquad 1 \leftrightarrow 2\pi \, \delta(\omega) \tag{17} $$

<br>

- 한 주파수에 모든 성분이 모여 있으므로 밀도가 무한대, 즉 임펄스가 되는 것입니다.
- 사각 펄스의 폭을 점점 넓히는 것으로도 이해할 수 있습니다. $$ T_{1} $$ 이 커질수록 스펙트럼 $$ \frac{2\sin{(\omega T_{1})}}{\omega} $$ 의 가운데 높이 $$ 2T_{1} $$ 은 끝없이 커지고 폭 $$ \frac{\pi}{T_{1}} $$ 는 0으로 줄어듭니다. 넓이는 항상 $$ 2\pi x(0) = 2\pi $$ 로 일정합니다. 그래서 $$ T_{1} \to \infty $$ 이면 넓이가 $$ 2\pi $$ 인 임펄스가 됩니다.
- 이 결과는 $$ \int_{-\infty}^{\infty} e^{-j\omega t} dt = 2\pi\delta(\omega) $$ 라고 쓸 수도 있습니다. 앞으로 자주 등장하는 관계식입니다.
- 오일러 공식을 사용하면 정현파도 바로 구할 수 있습니다.

<br>

- $$ \cos{(\omega_{0}t)} = \frac{1}{2} e^{j\omega_{0}t} + \frac{1}{2} e^{-j\omega_{0}t} \leftrightarrow \pi \left[ \delta(\omega - \omega_{0}) + \delta(\omega + \omega_{0}) \right] \tag{18} $$

- $$ \sin{(\omega_{0}t)} = \frac{1}{2j} e^{j\omega_{0}t} - \frac{1}{2j} e^{-j\omega_{0}t} \leftrightarrow \frac{\pi}{j} \left[ \delta(\omega - \omega_{0}) - \delta(\omega + \omega_{0}) \right] \tag{19} $$

<br>

- &#8203;$$ \cos $$ 의 스펙트럼은 $$ \pm\omega_{0} $$ 에 서 있는 넓이 $$ \pi $$ 인 임펄스 두 개, $$ \sin $$ 의 스펙트럼은 오른쪽이 $$ \frac{\pi}{j} = -j\pi $$ , 왼쪽이 $$ j\pi $$ 인 임펄스 두 개입니다. 크기는 똑같고 위상만 다릅니다. $$ \sin $$ 이 $$ \cos $$ 을 4분의 1 주기 늦춘 것이라는 사실이 $$ -j = e^{-j\pi/2} $$ 로 나타난 것입니다.

<br>

#### **푸리에 급수가 있는 모든 신호**

<br>

- 주기 신호는 $$ \sum_{k} a_{k} e^{jk\omega_{0}t} $$ 이므로 각 항에 식 (17)를 적용하면 됩니다. 즉, **푸리에 급수 계수에 $$ 2\pi $$ 를 곱한 임펄스를 $$ k\omega_{0} $$ 마다 세운 것**입니다.

<br>

- $$ x(t) = \sum_{k=-\infty}^{\infty} a_{k} \, e^{jk\omega_{0}t} \quad \leftrightarrow \quad X(j\omega) = \sum_{k=-\infty}^{\infty} 2\pi a_{k} \, \delta(\omega - k\omega_{0}) \tag{20} $$

<br>

- 이제 주기 신호와 주기가 없는 신호를 **같은 그래프 위에** 그릴 수 있게 되었습니다. 스펙트럼에 매끄러운 곡선이 있으면 주기가 없는 성분이고, 임펄스가 서 있으면 주기적인 성분입니다. 실제 측정한 스펙트럼에서 뾰족한 peak를 보면 "일정하게 반복되는 무언가가 있구나"라고 읽을 수 있습니다. 자동차 엔진의 진동이나 전원의 60 Hz 잡음이 이렇게 나타납니다.
- **예제 1** : 주기적인 사각파는 $$ a_{k} = \frac{\sin{(k\omega_{0}T_{1})}}{k\pi} $$ 이므로 넓이가 $$ 2\pi a_{k} = \frac{2\sin{(k\omega_{0}T_{1})}}{k} $$ 인 임펄스들입니다. $$ T = 4T_{1} $$ 이면 $$ k = 0 $$ 에서 $$ \pi $$ , $$ k = \pm 1 $$ 에서 $$ 2 $$ , $$ k = \pm 2 $$ 에서 0, $$ k = \pm 3 $$ 에서 $$ -\frac{2}{3} $$ 입니다.
- **예제 2** : impulse train(임펄스열)은 $$ a_{k} = \frac{1}{T} $$ 이므로 다음과 같습니다.

<br>

- $$ \sum_{n=-\infty}^{\infty} \delta(t - nT) \leftrightarrow \frac{2\pi}{T} \sum_{k=-\infty}^{\infty} \delta\left( \omega - \frac{2\pi k}{T} \right) \tag{21} $$

<br>

- **impulse train의 변환은 다시 impulse train입니다.** 시간 간격 $$ T $$ 를 넓히면 주파수 간격 $$ \frac{2\pi}{T} $$ 는 좁아집니다. 샘플링 정리의 핵심이 되는 식이므로 꼭 기억해 두시기 바랍니다.
- 예를 들어 $$ T = 0.5 $$ 이면 주파수 간격은 $$ 4\pi = 12.6 $$ 이고 임펄스의 넓이도 $$ 12.6 $$ 입니다. $$ T = 1 $$ 로 늘리면 간격과 넓이가 모두 절반인 $$ 6.28 $$ 이 됩니다.

<br>

## **푸리에 변환의 성질**

<br>

- 성질을 익히는 목적은 두 가지입니다. 하나는 이미 아는 변환에서 새로운 변환을 적분 없이 얻는 것이고, 다른 하나는 시간에서의 조작이 주파수에서 무엇을 뜻하는지 이해하는 것입니다. 두 번째가 실제 업무에서는 더 중요합니다.
- 가장 기본이 되는 `선형성`은 적분을 나눌 수 있다는 사실에서 바로 나옵니다. $$ ax(t) + by(t) \leftrightarrow aX(j\omega) + bY(j\omega) $$ 이므로, 복잡한 신호는 아는 신호의 합으로 나눈 뒤 각각 변환하여 더하면 됩니다.

<br>

#### **시간 이동과 주파수 이동**

<br>

- &#8203;$$ x(t - t_{0}) $$ 의 변환에서 $$ \tau = t - t_{0} $$ 로 바꾸면 다음과 같습니다.

<br>

- $$ x(t - t_{0}) \leftrightarrow \int_{-\infty}^{\infty} x(\tau) \, e^{-j\omega(\tau + t_{0})} \, d\tau = e^{-j\omega t_{0}} X(j\omega) \tag{22} $$

<br>

- &#8203;$$ \vert e^{-j\omega t_{0}}\vert = 1 $$ 이므로 크기는 그대로이고 위상만 $$ -\omega t_{0} $$ 만큼 바뀝니다. 같은 시간을 지연시키더라도 주파수가 높으면 더 많이 회전해야 하므로 위상이 $$ \omega $$ 에 비례합니다.
- 숫자로 확인해 보겠습니다. 0.1초를 지연시키면 $$ \omega = \pi $$ (주기 2초)인 성분은 $$ 0.1\pi = 18^{\circ} $$ , $$ \omega = 10\pi $$ (주기 0.2초)인 성분은 $$ \pi = 180^{\circ} $$ 회전합니다. 두 번째 성분에게 0.1초는 정확히 반 주기이므로 위아래가 뒤집힙니다. 시간은 똑같이 늦어졌지만 각도는 10배 차이가 납니다.
- 반대로 어떤 시스템의 위상이 $$ \omega $$ 에 정확히 비례하면 모든 성분이 같은 시간만큼 늦어지므로 신호의 모양이 유지됩니다. 비례하지 않으면 성분마다 다르게 늦어져서 모양이 일그러집니다. 이 이야기는 [6장](https://gaussian37.io/ee-signal-time_frequency/)에서 자세히 다룹니다.

<br>
<center><iframe src="../assets/img/ee/signal/ctft/04_shift.html" title="시간을 이동하면 위상만 바뀝니다" width="100%" height="495" style="border:0" loading="lazy"></iframe></center>
<br>

- **실험해 보기** : 다음 순서로 움직여 보시기 바랍니다.
    - ① $$ t_{0} $$ 를 움직이면서 크기 그래프를 보세요. 전혀 변하지 않습니다.
    - ② 위상 그래프는 $$ t_{0} $$ 가 양수이면 내려가는 직선, 음수이면 올라가는 직선이 되고, $$ \vert t_{0}\vert $$ 가 클수록 가팔라집니다.
    - ③ 위상이 갑자기 뛰는 것처럼 보이는 곳은 $$ \pi $$ 와 $$ -\pi $$ 가 같은 각도이기 때문에 이어서 그린 것일 뿐, 실제로 끊어진 것이 아닙니다.

<br>

- 반대로 시간에서 $$ e^{j\omega_{0}t} $$ 를 곱하면 스펙트럼이 이동합니다.

<br>

- $$ e^{j\omega_{0}t} x(t) \leftrightarrow \int_{-\infty}^{\infty} x(t) \, e^{-j(\omega - \omega_{0})t} \, dt = X(j(\omega - \omega_{0})) \tag{23} $$

<br>

- 지수를 $$ e^{-j\omega t}e^{j\omega_{0}t} = e^{-j(\omega - \omega_{0})t} $$ 로 합치면 식 (7)에서 $$ \omega $$ 자리에 $$ \omega - \omega_{0} $$ 가 들어간 모양이 됩니다. $$ \omega = 0 $$ 에 있던 값이 $$ \omega = \omega_{0} $$ 로 옮겨졌으므로 **오른쪽으로 $$ \omega_{0} $$ 만큼** 이동한 것입니다. 시간 이동과 주파수 이동을 나란히 놓으면 서로 거울에 비친 모습입니다. 한쪽에서 이동하면 다른 쪽에서는 회전하는 지수가 곱해집니다.

<br>

- **예제** : 아래 계단 모양 신호의 변환을 구해 보겠습니다. 폭이 1인 펄스 $$ x_{1} $$ 과 폭이 3인 펄스 $$ x_{2} $$ 를 2.5만큼 이동하여 더한 신호입니다.

<br>
<center><img src="../assets/img/ee/signal/ctft/fig_stair.png" alt="계단 모양 신호를 두 개의 사각 펄스로 나눈 모습" style="width: 780px;"/></center>
<br>

- $$ x(t) = \frac{1}{2} x_{1}(t - 2.5) + x_{2}(t - 2.5) \tag{24} $$

<br>

- 식 (14)에 $$ T_{1} = \frac{1}{2} $$ 과 $$ T_{1} = \frac{3}{2} $$ 을 넣고 식 (22)를 적용합니다.

<br>

- $$ X(j\omega) = e^{-j2.5\omega} \left[ \frac{1}{2} \cdot \frac{2\sin{(\omega/2)}}{\omega} + \frac{2\sin{(3\omega/2)}}{\omega} \right] $$

- $$ = e^{-j2.5\omega} \cdot \frac{\sin{(\omega/2)} + 2\sin{(3\omega/2)}}{\omega} \tag{25} $$

<br>

- &#8203;$$ \omega \to 0 $$ 으로 검산해 보겠습니다. $$ \sin{\theta} \approx \theta $$ 이므로 분자는 $$ \frac{\omega}{2} + 3\omega = 3.5\omega $$ 이고 $$ X(j0) = 3.5 $$ 입니다. 그림에서 신호의 넓이는 $$ 0.5 \times 1 + 1 \times 3 = 3.5 $$ 로 같습니다. 두 펄스 모두 2.5를 중심으로 하므로 지수 $$ e^{-j2.5\omega} $$ 가 앞으로 깔끔하게 묶여 나왔습니다.

<br>

#### **time scaling과 반전**

<br>

- &#8203;$$ x(at) $$ 에서 $$ \tau = at $$ 로 바꾸면 $$ dt = d\tau/a $$ 입니다. $$ a \gt 0 $$ 일 때는 다음과 같습니다.

<br>

- $$ \int_{-\infty}^{\infty} x(at) \, e^{-j\omega t} \, dt = \frac{1}{a} \int_{-\infty}^{\infty} x(\tau) \, e^{-j(\omega/a)\tau} \, d\tau = \frac{1}{a} X\left( \frac{j\omega}{a} \right) \tag{26} $$

<br>

- &#8203;$$ a \lt 0 $$ 이면 적분의 위아래 끝이 바뀌어 부호가 하나 더 생기므로 두 경우를 합쳐 절댓값으로 씁니다.

<br>

- $$ x(at) \leftrightarrow \frac{1}{\vert a\vert } X\left( \frac{j\omega}{a} \right), \qquad x(-t) \leftrightarrow X(-j\omega) \tag{27} $$

<br>

- 녹음을 2배로 빠르게 재생하면( $$ a = 2 $$ ) 스펙트럼이 2배로 넓어져 소리가 높아집니다. **시간에서 압축하면 주파수에서 늘어납니다.** 짧은 신호를 보내려면 넓은 주파수 대역이 필요하다는 통신과 레이더의 기본 원리이기도 합니다.
- 앞에 곱해진 $$ \frac{1}{\vert a\vert } $$ 는 넓이를 맞추기 위한 것입니다. 시간에서 2배로 압축하면 신호의 넓이가 절반이 되고, $$ X(j0) $$ 는 신호의 넓이이므로 절반이 되어야 합니다.
- **레이더로 생각해 보기** : 폭이 $$ 1 \, \mu\text{s} $$ 인 펄스의 스펙트럼은 $$ \omega T_{1} = \pi $$ , 즉 $$ f = \frac{1}{2T_{1}} = 1 \, \text{MHz} $$ 에서 처음 0이 됩니다. 이 펄스를 쏘아서 물체까지의 거리를 재면, 왕복하는 동안 펄스가 차지하는 길이의 절반인 $$ \frac{3 \times 10^{8} \times 10^{-6}}{2} = 150 \, \text{m} $$ 보다 가까이 붙어 있는 두 물체는 반사 신호가 겹쳐서 구별하기 어렵습니다. 15 cm까지 구별하려면 펄스를 1000분의 1로 줄여야 하고, 그러면 필요한 대역폭은 1000배인 $$ 1 \, \text{GHz} $$ 가 됩니다. 자동차용 레이더가 넓은 대역폭을 사용하는 이유가 바로 이 time scaling(시간 배율) 성질입니다.

<br>

#### **미분과 적분**

<br>

- 식 (6)의 양변을 $$ t $$ 로 미분하면 적분 안에서 $$ e^{j\omega t} $$ 만 미분되어 $$ j\omega $$ 가 나옵니다.

<br>

- $$ \frac{dx(t)}{dt} = \frac{1}{2\pi} \int_{-\infty}^{\infty} j\omega X(j\omega) \, e^{j\omega t} \, d\omega \quad \Rightarrow \quad \frac{dx(t)}{dt} \leftrightarrow j\omega X(j\omega) \tag{28} $$

<br>

- 미분한 신호의 역변환 식 안에 $$ j\omega X(j\omega) $$ 가 $$ X(j\omega) $$ 의 자리에 들어 있으므로, 이것이 미분한 신호의 변환입니다. $$ e^{-at}u(t) $$ 로 확인해 보겠습니다. 미분하면 $$ t = 0 $$ 에서 0에서 1로 뛰므로 임펄스가 생기고, 그 뒤는 $$ -ae^{-at}u(t) $$ 입니다. 각각 변환하면 $$ 1 - \frac{a}{a + j\omega} = \frac{j\omega}{a + j\omega} $$ 로 원래 변환에 $$ j\omega $$ 를 곱한 것과 같습니다.
- &#8203;$$ j\omega $$ 를 곱한다는 것은 주파수가 높을수록 크게 만든다는 뜻이므로, 미분은 고역 통과 필터처럼 동작하고 잡음을 키웁니다. 반대로 적분은 $$ \omega $$ 로 나누므로 높은 주파수를 줄여 신호를 매끄럽게 합니다.
- **미분이 곱셈으로 바뀌었습니다.** 적분은 반대로 $$ j\omega $$ 로 나누면 되지만, 미분할 때 사라진 상수(평균값)를 되살리는 항이 하나 더 필요합니다.
- 예를 들어 $$ x(t) $$ 와 $$ x(t) + 5 $$ 는 미분하면 똑같습니다. 미분한 결과만 보고는 원래 신호에 상수 5가 있었는지 알 수 없습니다. 그래서 적분할 때는 상수의 변환인 $$ \delta(\omega) $$ 항이 따로 필요합니다.

<br>

- $$ \int_{-\infty}^{t} x(\tau) \, d\tau \leftrightarrow \frac{1}{j\omega} X(j\omega) + \pi X(j0) \, \delta(\omega) \tag{29} $$

<br>

- &#8203;$$ x(t) = \delta(t) $$ 를 넣으면 $$ X(j\omega) = 1 $$ 이고 임펄스를 적분한 것은 단위 계단이므로 다음을 얻습니다. 단위 계단의 평균값이 $$ \frac{1}{2} $$ 이고 상수 $$ \frac{1}{2} $$ 의 변환이 $$ \pi\delta(\omega) $$ 라는 것과 일치합니다.

<br>

- $$ u(t) \leftrightarrow \frac{1}{j\omega} + \pi \, \delta(\omega) \tag{30} $$

<br>

- 다른 방법으로도 확인해 보겠습니다. $$ u(t) $$ 는 상수 $$ \frac{1}{2} $$ 과, $$ t \lt 0 $$ 에서 $$ -\frac{1}{2} $$ 이고 $$ t \gt 0 $$ 에서 $$ \frac{1}{2} $$ 인 신호의 합입니다. 상수의 변환은 $$ \frac{1}{2} \cdot 2\pi\delta(\omega) = \pi\delta(\omega) $$ 입니다. 두 번째 신호는 평균이 0이고 미분하면 $$ \delta(t) $$ 이므로 $$ j\omega $$ 로 나눈 $$ \frac{1}{j\omega} $$ 입니다. 더하면 식 (30)과 같습니다.
- 만약 $$ e^{-at}u(t) $$ 의 결과 $$ \frac{1}{a + j\omega} $$ 에 $$ a = 0 $$ 을 그냥 넣으면 $$ \frac{1}{j\omega} $$ 만 나와서 임펄스를 빠뜨리게 됩니다. $$ a = 0 $$ 은 적분이 수렴하지 않는 경우여서 공식을 그대로 사용할 수 없습니다.

<br>

- **예제** : $$ \vert t\vert \lt 1 $$ 에서 $$ x(t) = t $$ 이고 나머지는 0인 신호의 변환을 구해 보겠습니다. 미분하면 $$ \vert t\vert \lt 1 $$ 에서 기울기 1인 사각 펄스와, 양 끝에서 값이 1만큼 떨어지는 두 개의 임펄스가 됩니다. ( $$ t = -1 $$ 에서는 0에서 $$ -1 $$ 로, $$ t = 1 $$ 에서는 1에서 0으로 떨어집니다.)

<br>

- $$ g(t) = \frac{dx(t)}{dt} \leftrightarrow G(j\omega) = \frac{2\sin{\omega}}{\omega} - e^{j\omega} - e^{-j\omega} = \frac{2\sin{\omega}}{\omega} - 2\cos{\omega} \tag{31} $$

<br>

- &#8203;$$ x(t) $$ 의 끝값이 0이므로 $$ G(j0) = 0 $$ 입니다. 따라서 식 (29)의 임펄스 항이 없고 $$ j\omega $$ 로 나누기만 하면 됩니다.

<br>

- $$ X(j\omega) = \frac{G(j\omega)}{j\omega} = \frac{2}{j\omega^{2}} \left( \sin{\omega} - \omega\cos{\omega} \right) \tag{32} $$

<br>

- 식이 복잡하므로 $$ \omega $$ 가 아주 작을 때의 값으로 검산해 보겠습니다. $$ \sin{\omega} \approx \omega - \frac{\omega^{3}}{6}, \ \cos{\omega} \approx 1 - \frac{\omega^{2}}{2} $$ 를 넣으면 괄호 안은 $$ -\frac{\omega^{3}}{6} + \frac{\omega^{3}}{2} = \frac{\omega^{3}}{3} $$ 이므로 $$ X(j\omega) \approx \frac{2\omega}{3j} = -\frac{2j\omega}{3} $$ 입니다. 한편 정의에서 $$ e^{-j\omega t} \approx 1 - j\omega t $$ 를 넣으면 $$ \int_{-1}^{1} t(1 - j\omega t)dt = -j\omega \cdot \frac{2}{3} $$ 로 같습니다.
- &#8203;$$ x(t) $$ 가 실수인 기함수이므로 결과가 순허수인 기함수라는 것도 확인할 수 있습니다.

<br>

- 주파수에서 미분하는 성질도 있습니다. 식 (7)를 $$ \omega $$ 로 미분하면 $$ -jt $$ 가 나오므로, 양변에 $$ j $$ 를 곱하면 다음과 같습니다. 식 (10)에 적용하면 식 (12)가 바로 나옵니다.

<br>

- $$ t \, x(t) \leftrightarrow j \frac{dX(j\omega)}{d\omega}, \qquad t \, e^{-at} u(t) \leftrightarrow j \frac{d}{d\omega} \left( \frac{1}{a + j\omega} \right) = \frac{1}{(a + j\omega)^{2}} \tag{33} $$

<br>

#### **켤레 대칭**

<br>

- &#8203;$$ x(t) $$ 가 실수이면 $$ x^{*}(t) = x(t) $$ 입니다. 식 (7)의 켤레를 취하면 지수의 부호만 바뀌므로 다음과 같습니다.

<br>

- $$ X^{*}(j\omega) = \left[ \int_{-\infty}^{\infty} x(t) \, e^{-j\omega t} \, dt \right]^{*} = \int_{-\infty}^{\infty} x(t) \, e^{j\omega t} \, dt = X(-j\omega) \tag{34} $$

<br>

- 즉, 음의 주파수의 값은 양의 주파수의 값의 켤레입니다. 이것을 크기와 위상으로 나누면 다음과 같습니다.

<br>

- $$ \vert X(-j\omega)\vert = \vert X(j\omega)\vert , \qquad \angle X(-j\omega) = -\angle X(j\omega) \tag{35} $$

<br>

- **실수 신호의 크기 스펙트럼은 좌우 대칭, 위상 스펙트럼은 원점 대칭입니다.** 그래서 실제 장비의 화면에는 $$ \omega \gt 0 $$ 쪽만 표시하는 경우가 많습니다.
- 신호를 우함수와 기함수로 나누면 우함수 부분의 변환은 $$ \text{Re}\{X(j\omega)\} $$ , 기함수 부분의 변환은 $$ j \, \text{Im}\{X(j\omega)\} $$ 입니다. 예를 들어 $$ e^{-a\vert t\vert } $$ 는 $$ e^{-at}u(t) $$ 의 우함수 부분의 2배이므로 $$ 2 \, \text{Re}\{ \frac{1}{a+j\omega} \} = \frac{2a}{a^{2}+\omega^{2}} $$ 로 식 (13)를 다시 얻습니다.
- 앞의 표에서 확인해 보면 $$ e^{-t}u(t) $$ 는 $$ \omega = 1 $$ 에서 크기 $$ 0.707 $$ , 위상 $$ -45^{\circ} $$ 이고 $$ \omega = -1 $$ 에서는 $$ \frac{1}{1 - j} $$ 이므로 크기 $$ 0.707 $$ , 위상 $$ +45^{\circ} $$ 입니다.

<br>

| 시간 신호 | 스펙트럼 | 예 |
|---|---|---|
| 실수 | $$ X(-j\omega) = X^{*}(j\omega) $$ | $$ e^{-at}u(t) $$ |
| 실수이고 우함수 | 실수이고 우함수 | $$ e^{-a\vert t\vert } $$ , 사각 펄스 |
| 실수이고 기함수 | 순허수이고 기함수 | $$ \sin{(\omega_{0}t)} $$ , 앞 예제의 직선 신호 |

<br>

#### **duality(쌍대성)**

<br>

- 식 (6)와 식 (7)는 부호와 $$ 2\pi $$ 만 빼면 모양이 같습니다. 그래서 시간과 주파수의 역할을 바꾸어도 비슷한 관계가 성립합니다. $$ x(t) \leftrightarrow X(j\omega) $$ 라면 다음과 같습니다.

<br>

- $$ X(jt) \leftrightarrow 2\pi \, x(-\omega) \tag{36} $$

<br>

- 증명은 문자를 바꾸어 쓰는 것이 전부입니다. 식 (6)의 양변에 $$ 2\pi $$ 를 곱하면 $$ 2\pi x(t) = \int X(j\omega)e^{j\omega t}d\omega $$ 입니다. 이 식은 어떤 문자를 사용해도 성립하므로 $$ t $$ 자리에 $$ -\omega $$ 를, 적분 변수 $$ \omega $$ 자리에 $$ t $$ 를 넣습니다.

<br>

- $$ 2\pi \, x(-\omega) = \int_{-\infty}^{\infty} X(jt) \, e^{-j\omega t} \, dt \tag{37} $$

<br>

- 오른쪽은 정확히 "시간 신호 $$ X(jt) $$ 의 푸리에 변환"입니다.
- **사용하는 방법** : 구하려는 시간 신호의 모양이 이미 아는 **스펙트럼**의 모양과 같을 때 사용합니다. 스펙트럼의 $$ \omega $$ 를 $$ t $$ 로 바꾸고, 원래 시간 신호의 $$ t $$ 를 $$ -\omega $$ 로 바꾸고 $$ 2\pi $$ 를 곱하면 끝입니다.

<br>

- **예제** : $$ g(t) = \frac{2}{1 + t^{2}} $$ 의 변환은 직접 적분하기 어렵습니다. 하지만 $$ e^{-\vert t\vert } \leftrightarrow \frac{2}{1 + \omega^{2}} $$ 를 알고 있으므로 duality로 바로 구할 수 있습니다.

<br>

- $$ \frac{2}{1 + t^{2}} \leftrightarrow 2\pi \, e^{-\vert -\omega\vert } = 2\pi \, e^{-\vert \omega\vert } \tag{38} $$

<br>

- 식 (8)로 검산하면 $$ \omega = 0 $$ 에서 $$ 2\pi $$ 이고, 신호의 넓이는 $$ \int \frac{2}{1 + t^{2}}dt = 2\left[ \tan^{-1}{t} \right]_{-\infty}^{\infty} = 2\pi $$ 로 맞습니다.
- 사각 펄스와 sinc의 관계인 식 (14)와 식 (15)도 duality의 예입니다.

<br>

#### **예제 : 변환해도 모양이 바뀌지 않는 신호**

<br>

- 사각 펄스는 sinc가 되고 지수는 분수가 되었습니다. 변환해도 같은 모양으로 남는 신호가 있을까요? 종 모양의 가우시안 $$ x(t) = e^{-t^{2}/2} $$ 이 그렇습니다. 적분을 직접 하지 않고 지금까지 배운 성질만으로 확인해 보겠습니다.
- **1단계** : $$ x(t) $$ 를 미분하면 자기 자신에 $$ -t $$ 를 곱한 것이 됩니다. $$ \frac{dx(t)}{dt} = -t \, x(t) $$ 입니다.
- **2단계** : 양변을 변환합니다. 왼쪽은 미분 성질에 의해 $$ j\omega X(j\omega) $$ 입니다. 오른쪽은 식 (33)에 의해 $$ t \, x(t) $$ 의 변환이 $$ j\frac{dX(j\omega)}{d\omega} $$ 이므로 여기에 $$ -1 $$ 을 곱하면 됩니다.

<br>

- $$ j\omega X(j\omega) = -j\frac{dX(j\omega)}{d\omega} \quad \Rightarrow \quad \frac{dX(j\omega)}{d\omega} = -\omega X(j\omega) \tag{39} $$

<br>

- **3단계** : 1단계의 식과 비교해 보면 $$ t $$ 가 $$ \omega $$ 로 바뀌었을 뿐 똑같은 미분방정식입니다. 따라서 해의 모양도 같아서 $$ X(j\omega) = X(j0) \, e^{-\omega^{2}/2} $$ 입니다. $$ X(j0) $$ 는 신호의 넓이이고, 잘 알려진 적분값 $$ \sqrt{2\pi} $$ 입니다.

<br>

- $$ e^{-t^{2}/2} \leftrightarrow \sqrt{2\pi} \, e^{-\omega^{2}/2} \tag{40} $$

<br>

- 컴퓨터로 $$ \omega = 1.5 $$ 에서 적분해 보면 $$ 0.8138 $$ 이고 공식의 값도 $$ 0.8138 $$ 입니다.
- 시간에서 폭을 $$ \sigma $$ 배로 넓힌 $$ e^{-t^{2}/2\sigma^{2}} $$ 은 time scaling 성질에 의해 주파수에서 폭이 $$ \frac{1}{\sigma} $$ 배로 좁아집니다. 시간의 폭 $$ \sigma $$ 와 주파수의 폭 $$ \frac{1}{\sigma} $$ 을 곱하면 항상 1입니다. 다른 신호에도 같은 방법으로 폭을 정하면(에너지가 퍼진 정도의 표준편차로 비교합니다) 이 곱이 가우시안보다 작은 신호는 없다는 것이 알려져 있습니다. **시간과 주파수에서 동시에 가장 좁은 신호**가 가우시안입니다. 물결도 전혀 생기지 않으므로 이미지를 흐리게 하거나 신호의 시간과 주파수를 함께 분석할 때 자주 사용합니다.

<br>

#### **파스발 정리**

<br>

- 신호의 전체 에너지는 시간에서 계산해도, 주파수에서 계산해도 같습니다. 물건의 값을 원으로 계산하든 달러로 계산하든 가치가 같은 것처럼, 보는 방법만 바뀌었기 때문입니다. $$ \vert x(t)\vert ^{2} = x(t)x^{*}(t) $$ 로 쓰고 $$ x^{*}(t) $$ 에 식 (6)의 켤레를 넣은 다음 적분 순서를 바꿉니다.

<br>

- $$ \int_{-\infty}^{\infty} \vert x(t)\vert ^{2} \, dt = \int_{-\infty}^{\infty} x(t) \left[ \frac{1}{2\pi} \int_{-\infty}^{\infty} X^{*}(j\omega) \, e^{-j\omega t} \, d\omega \right] dt $$

- $$ = \frac{1}{2\pi} \int_{-\infty}^{\infty} X^{*}(j\omega) \underbrace{\left[ \int_{-\infty}^{\infty} x(t) \, e^{-j\omega t} \, dt \right]}_{X(j\omega)} d\omega = \frac{1}{2\pi} \int_{-\infty}^{\infty} \vert X(j\omega)\vert ^{2} \, d\omega \tag{41} $$

<br>

- &#8203;$$ \vert X(j\omega)\vert ^{2} $$ 을 `에너지 밀도 스펙트럼`이라고 하며, 어떤 주파수 구간에 에너지가 얼마나 있는지 알려줍니다.
- **대역폭 정하기** : $$ x(t) = e^{-t}u(t) $$ 의 에너지는 시간에서 $$ \int_{0}^{\infty} e^{-2t}dt = \frac{1}{2} $$ 입니다. 주파수에서 $$ \vert \omega\vert \lt W $$ 에 들어 있는 에너지는 다음과 같습니다.

<br>

- $$ \frac{1}{2\pi} \int_{-W}^{W} \frac{d\omega}{1 + \omega^{2}} = \frac{1}{2\pi} \cdot 2\tan^{-1}{W} = \frac{1}{\pi}\tan^{-1}{W} \tag{42} $$

<br>

| $$ W $$ | $$ 1 $$ | $$ 5 $$ | $$ 10 $$ | $$ \infty $$ |
|:---:|:---:|:---:|:---:|:---:|
| 에너지 | $$ 0.25 $$ | $$ 0.437 $$ | $$ 0.468 $$ | $$ 0.5 $$ |
| 비율 | $$ 50\% $$ | $$ 87.4\% $$ | $$ 93.7\% $$ | $$ 100\% $$ |

<br>

- &#8203;$$ W \to \infty $$ 에서 정확히 $$ \frac{1}{2} $$ 이 되어 시간에서 구한 값과 같습니다. 스펙트럼은 끝없이 이어지지만, "에너지의 94%를 담으려면 $$ \vert \omega\vert \lt 10 $$ 까지만 처리하면 된다"처럼 필요한 대역폭을 정할 수 있습니다.

<br>

- **예제** : 스펙트럼이 아래와 같을 때 에너지 $$ E $$ 와 $$ D = \left. \frac{dx(t)}{dt} \right\vert _{t=0} $$ 를 시간 신호를 구하지 않고 계산해 보겠습니다.

<br>
<center><img src="../assets/img/ee/signal/ctft/fig_parseval.png" alt="예제에 사용하는 두 개의 스펙트럼" style="width: 680px;"/></center>
<br>

- (a)의 에너지는 $$ \vert X\vert ^{2} $$ 이 $$ \frac{1}{2} \lt \vert \omega\vert \lt 1 $$ 에서 $$ \pi $$ , $$ \vert \omega\vert \lt \frac{1}{2} $$ 에서 $$ \frac{\pi}{4} $$ 이므로 넓이를 더하면 됩니다.

<br>

- $$ E = \frac{1}{2\pi} \left[ \pi \cdot \frac{1}{2} + \frac{\pi}{4} \cdot 1 + \pi \cdot \frac{1}{2} \right] = \frac{5}{8} \tag{43} $$

<br>

- &#8203;$$ D $$ 는 미분 성질 (28)의 역변환에 $$ t = 0 $$ 을 넣은 것입니다. (a)는 $$ X $$ 가 우함수이므로 $$ \omega X $$ 는 기함수가 되어 적분하면 0입니다.

<br>

- $$ D = \frac{1}{2\pi} \int_{-\infty}^{\infty} j\omega X(j\omega) \, d\omega = 0 \tag{44} $$

<br>

- (b)는 $$ \vert X\vert ^{2} = \pi $$ 가 $$ \vert \omega\vert \lt 1 $$ 에서 일정하므로 $$ E = \frac{1}{2\pi} \cdot 2\pi = 1 $$ 이고, $$ D $$ 는 다음과 같습니다.

<br>

- $$ D = \frac{1}{2\pi} \left[ \int_{-1}^{0} j\omega(-j\sqrt{\pi}) \, d\omega + \int_{0}^{1} j\omega(j\sqrt{\pi}) \, d\omega \right] = \frac{\sqrt{\pi}}{2\pi} \left[ -\frac{1}{2} - \frac{1}{2} \right] = -\frac{1}{2\sqrt{\pi}} \tag{45} $$

<br>

## **컨볼루션과 곱셈**

<br>

#### **컨볼루션 성질**

<br>

- 푸리에 변환을 배우는 가장 중요한 이유입니다.
- 2장에서 컨볼루션을 계산할 때를 떠올려 보시기 바랍니다. 신호를 뒤집고, 옮기고, 곱하고, 겹치는 구간을 나누어 적분해야 했습니다. 이제 그 과정이 곱셈 한 번으로 바뀝니다.
- &#8203;$$ y(t) = x(t) * h(t) $$ 를 변환해 보겠습니다. 적분의 순서를 바꾸어 $$ t $$ 에 대해 먼저 적분합니다.

<br>

- $$ Y(j\omega) = \int_{-\infty}^{\infty} \left[ \int_{-\infty}^{\infty} x(\tau) \, h(t - \tau) \, d\tau \right] e^{-j\omega t} \, dt = \int_{-\infty}^{\infty} x(\tau) \underbrace{\left[ \int_{-\infty}^{\infty} h(t - \tau) \, e^{-j\omega t} \, dt \right]}_{e^{-j\omega\tau} H(j\omega)} d\tau $$

<br>

- 대괄호 안은 $$ \tau $$ 만큼 지연된 $$ h(t) $$ 의 변환이므로 식 (22)를 사용했습니다. $$ H(j\omega) $$ 를 밖으로 꺼내면 남은 적분은 $$ X(j\omega) $$ 입니다.

<br>

- $$ y(t) = x(t) * h(t) \quad \leftrightarrow \quad Y(j\omega) = X(j\omega) \, H(j\omega) \tag{46} $$

<br>

- **시간의 컨볼루션은 주파수의 곱셈입니다.** 임펄스 응답의 푸리에 변환 $$ H(j\omega) $$ 가 앞의 글에서 정의한 `주파수 응답`이며, 각 주파수를 몇 배로 만들지 나타냅니다. 여러 시스템을 직렬로 연결하면 주파수 응답끼리 곱하면 되고, 순서를 바꾸어도 결과가 같다는 것도 곱셈의 교환법칙으로 바로 이해됩니다. 단, 주파수 응답은 안정한 시스템에서 정의됩니다. $$ \int \vert h(t)\vert dt \lt \infty $$ 이어야 식 (7)의 적분이 수렴하기 때문입니다.
- 왜 이렇게 간단해지는지는 고유 함수로 설명할 수 있습니다. 식 (6)에서 $$ x(t) $$ 는 정현파 $$ e^{j\omega t} $$ 의 모음입니다. LTI 시스템은 각 정현파를 $$ H(j\omega) $$ 배로 만들 뿐 서로 섞지 않습니다. 그러므로 주파수마다 독립적으로 곱하기만 하면 됩니다.

<br>

| 주파수 응답 | 시간에서 하는 일 |
|---|---|
| $$ H(j\omega) = e^{-j\omega t_{0}} $$ | $$ t_{0} $$ 만큼 지연 |
| $$ H(j\omega) = j\omega $$ | 미분 |
| $$ H(j\omega) = \frac{1}{j\omega} + \pi\delta(\omega) $$ | 적분 ( $$ h(t) = u(t) $$ ) |
| $$ H(j\omega) = \frac{1}{1 + j\omega RC} $$ | RC 저역 통과 필터 |

<br>

#### **이상적인 저역 통과 필터를 만들 수 없는 이유**

<br>

- [이전 글](https://gaussian37.io/ee-signal-fourier_series/)에서 이상 필터는 실제로 만들 수 없다고 하였습니다. 이제 그 이유를 확인할 수 있습니다. $$ \vert \omega\vert \lt \omega_{c} $$ 만 그대로 통과시키는 필터의 임펄스 응답은 식 (15)에 $$ W = \omega_{c} $$ 를 넣은 것입니다.

<br>

- $$ H(j\omega) = \begin{cases} 1, & \vert \omega\vert \lt \omega_{c} \\ 0, & \vert \omega\vert \gt \omega_{c} \end{cases} \quad \leftrightarrow \quad h(t) = \frac{\sin{(\omega_{c}t)}}{\pi t} \tag{47} $$

<br>

- 임펄스 응답은 $$ t = 0 $$ 에 임펄스를 넣었을 때의 출력입니다. 그런데 이 $$ h(t) $$ 는 $$ t \lt 0 $$ 에서도 0이 아닙니다. 예를 들어 $$ \omega_{c} = 1 $$ 이면 $$ h(-1) = \frac{\sin{1}}{\pi} = 0.268 $$ 입니다. **아직 넣지도 않은 임펄스에 1초 먼저 반응한다**는 뜻이므로 인과 시스템이 아니고, 실시간으로 동작하는 장치로는 만들 수 없습니다. 게다가 양쪽으로 무한히 이어집니다.
- 주파수에서 경계를 칼로 자른 듯이 수직으로 만들면 시간에서 끝없이 퍼지고, 반대로 RC 필터처럼 경계를 완만하게 하면 시간에서 짧고 인과적인 응답을 얻을 수 있습니다. 실제 필터는 이 둘 사이에서 타협한 것입니다.

<br>

- **이상 필터에 sinc를 넣으면** : $$ x(t) = \frac{\sin{(\omega_{i}t)}}{\pi t} $$ 를 위의 필터에 넣는 경우를 생각해 보겠습니다. 두 sinc의 컨볼루션을 시간에서 계산하는 것은 매우 어렵습니다. 하지만 주파수에서는 폭이 다른 두 사각 펄스의 곱이고, 1과 1을 곱하면 1이므로 **좁은 쪽만** 남습니다.

<br>

- $$ y(t) = \frac{\sin{(\omega_{0}t)}}{\pi t}, \qquad \omega_{0} = \min(\omega_{i}, \omega_{c}) \tag{48} $$

<br>

- 예를 들어 $$ \omega_{i} = 3, \ \omega_{c} = 5 $$ 이면 입력의 모든 성분이 passband(통과 대역) 안에 있으므로 출력은 입력과 똑같습니다.

<br>

#### **예제 : 두 지수 신호의 컨볼루션**

<br>

- **예제** : $$ h(t) = e^{-at}u(t), \ x(t) = e^{-bt}u(t) $$ ( $$ a, b \gt 0 $$ )일 때 출력을 구해 보겠습니다.

<br>

- $$ Y(j\omega) = \frac{1}{(a + j\omega)(b + j\omega)} \tag{49} $$

<br>

- 역변환하려면 아는 모양으로 나누어야 합니다. $$ a \ne b $$ 일 때 `부분분수(partial fraction)`로 나누면 다음과 같습니다. 통분해 보면 분자가 $$ \frac{(b + j\omega) - (a + j\omega)}{b - a} = 1 $$ 이 되어 맞다는 것을 확인할 수 있습니다.

<br>

- $$ Y(j\omega) = \frac{1}{b - a} \left[ \frac{1}{a + j\omega} - \frac{1}{b + j\omega} \right] \quad \Rightarrow \quad y(t) = \frac{1}{b - a} \left( e^{-at} - e^{-bt} \right) u(t) \tag{50} $$

<br>

- &#8203;$$ a = b $$ 이면 $$ Y(j\omega) = \frac{1}{(a + j\omega)^{2}} $$ 이므로 식 (12)에 의해 $$ y(t) = t e^{-at} u(t) $$ 입니다. 컨볼루션 적분을 한 번도 하지 않았습니다.
- **숫자로 확인** : $$ a = 1, \ b = 2 $$ 이면 $$ y(t) = (e^{-t} - e^{-2t})u(t) $$ 입니다. $$ t = 0 $$ 에서 0이고, 미분하여 0이 되는 $$ t = \ln{2} = 0.693 $$ 에서 최댓값 $$ \frac{1}{2} - \frac{1}{4} = 0.25 $$ 가 되었다가 다시 0으로 줄어듭니다. 넓이는 $$ 1 - \frac{1}{2} = \frac{1}{2} $$ 이고, $$ Y(j0) = \frac{1}{1 \times 2} = \frac{1}{2} $$ 과 같습니다. 2장에서 컨볼루션 적분으로 구했던 답과도 똑같습니다.
- &#8203;$$ a $$ 와 $$ b $$ 가 아주 가까워지면 어떻게 될까요? $$ b = a + \epsilon $$ 으로 놓으면 $$ \frac{e^{-at} - e^{-(a+\epsilon)t}}{\epsilon} = e^{-at} \cdot \frac{1 - e^{-\epsilon t}}{\epsilon} \to te^{-at} $$ 가 되어 두 경우가 자연스럽게 이어집니다.

<br>
<center><iframe src="../assets/img/ee/signal/ctft/05_conv.html" title="시간의 컨볼루션은 주파수의 곱셈" width="100%" height="465" style="border:0" loading="lazy"></iframe></center>
<br>

- **실험해 보기** : 다음 순서로 움직여 보시기 바랍니다.
    - ① $$ b = 1, \ a = 2 $$ 로 맞추면 본문에서 계산한 $$ y(t) = e^{-t} - e^{-2t} $$ 가 됩니다. peak의 높이가 0.25인지 확인해 보세요.
    - ② $$ a $$ 와 $$ b $$ 를 같게 만들면 $$ te^{-at} $$ 로 식이 바뀌지만 그래프는 끊김 없이 이어집니다.
    - ③ 주파수 그래프에서 출력이 항상 두 곡선의 곱인지 한 점을 골라 어림해 보세요.

<br>

#### **곱셈 성질**

<br>

- duality에 의해 반대도 성립합니다. 시간에서 곱하면 주파수에서는 컨볼루션이 됩니다.
- 직접 유도하는 방법은 컨볼루션 성질과 같습니다. $$ s(t) $$ 자리에 역변환 식을 넣고 적분 순서를 바꾸면 됩니다.

<br>

- $$ R(j\omega) = \int_{-\infty}^{\infty} \left[ \frac{1}{2\pi} \int_{-\infty}^{\infty} S(j\theta) \, e^{j\theta t} \, d\theta \right] p(t) \, e^{-j\omega t} \, dt $$

- $$ = \frac{1}{2\pi} \int_{-\infty}^{\infty} S(j\theta) \underbrace{\left[ \int_{-\infty}^{\infty} p(t) \, e^{-j(\omega - \theta)t} \, dt \right]}_{P(j(\omega - \theta))} d\theta $$

<br>

- 대괄호는 식 (7)에서 $$ \omega $$ 자리에 $$ \omega - \theta $$ 를 넣은 것입니다.

<br>

- $$ r(t) = s(t) \, p(t) \quad \leftrightarrow \quad R(j\omega) = \frac{1}{2\pi} \, S(j\omega) * P(j\omega) = \frac{1}{2\pi} \int_{-\infty}^{\infty} S(j\theta) \, P(j(\omega - \theta)) \, d\theta \tag{51} $$

<br>

- **예제 1** : $$ p(t) = \cos{(\omega_{0}t)} $$ 를 곱하는 경우입니다. $$ P(j\omega) $$ 는 $$ \pm\omega_{0} $$ 에 있는 두 개의 임펄스이고, 임펄스와 컨볼루션하면 그 위치로 이동합니다.

<br>

- $$ R(j\omega) = \frac{1}{2\pi} S(j\omega) * \pi \left[ \delta(\omega - \omega_{0}) + \delta(\omega + \omega_{0}) \right] = \frac{1}{2} S(j(\omega - \omega_{0})) + \frac{1}{2} S(j(\omega + \omega_{0})) \tag{52} $$

<br>

- 이것이 신호를 높은 주파수로 옮겨 보내는 `변조(modulation)`의 원리입니다.
- 사람의 목소리는 약 5 kHz 이하의 신호입니다. 여기에 1000 kHz의 정현파를 곱하면 995 kHz부터 1005 kHz까지로 옮겨집니다. 다른 방송국은 1020 kHz를 곱하면 서로 겹치지 않으므로 같은 공기를 통해 동시에 보낼 수 있습니다.
- 받은 쪽에서 원래 신호로 되돌리는 방법도 같습니다. $$ r(t) $$ 에 $$ \cos{(\omega_{0}t)} $$ 를 한 번 더 곱하면 $$ \cos^{2}{(\omega_{0}t)} = \frac{1}{2} + \frac{1}{2}\cos{(2\omega_{0}t)} $$ 이므로 다음과 같습니다.

<br>

- $$ r(t)\cos{(\omega_{0}t)} = \frac{1}{2}s(t) + \frac{1}{2}s(t)\cos{(2\omega_{0}t)} \tag{53} $$

<br>

- 첫 번째 항은 원래 신호의 절반이고, 두 번째 항은 $$ 2\omega_{0} $$ 근처로 멀리 옮겨졌으므로 저역 통과 필터로 없앨 수 있습니다. 라디오의 원리가 이 한 줄에 들어 있으며, [8장](https://gaussian37.io/ee-signal-communication_system/)에서 자세히 다룹니다.

<br>
<center><iframe src="../assets/img/ee/signal/ctft/06_modulation.html" title="정현파를 곱하면 스펙트럼이 이동합니다" width="100%" height="485" style="border:0" loading="lazy"></iframe></center>
<br>

- **실험해 보기** : 다음 순서로 움직여 보시기 바랍니다.
    - ① $$ \omega_{0} = 0 $$ 이면 원래 스펙트럼 그대로입니다. 값을 올리면 하나였던 peak가 둘로 갈라져 양쪽으로 멀어집니다.
    - ② 갈라진 peak의 높이는 원래의 절반입니다. 모양은 변하지 않습니다.
    - ③ $$ \omega_{0} $$ 가 작을 때는 두 peak가 겹칩니다. 겹치지 않으려면 얼마나 옮겨야 하는지 찾아보세요. 8장에서 반송파의 조건으로 다시 나옵니다.

<br>

- **예제 2** : $$ x(t) = \frac{\sin{(t)} \sin{(t/2)}}{(\pi t)^{2}} $$ 의 변환을 구해 보겠습니다. 두 sinc의 곱이므로 식 (15)에 의해 각각 $$ \vert \omega\vert \lt 1 $$ 과 $$ \vert \omega\vert \lt \frac{1}{2} $$ 인 높이 1의 사각 펄스입니다.

<br>

- $$ x(t) = \frac{\sin{(t)}}{\pi t} \cdot \frac{\sin{(t/2)}}{\pi t} \leftrightarrow \frac{1}{2\pi} \, X_{1}(j\omega) * X_{2}(j\omega) \tag{54} $$

<br>

- 폭이 2인 펄스와 폭이 1인 펄스의 컨볼루션은 겹치는 길이이므로 사다리꼴이 됩니다.
- 2장에서 한 것처럼 좁은 펄스를 밀면서 겹치는 길이를 구해 보겠습니다. $$ \omega $$ 는 좁은 펄스의 중심 위치입니다. 좁은 펄스는 $$ \omega - \frac{1}{2} $$ 부터 $$ \omega + \frac{1}{2} $$ 까지, 넓은 펄스는 $$ -1 $$ 부터 1까지 놓여 있습니다.
    - &#8203;$$ \vert \omega\vert \lt \frac{1}{2} $$ : 좁은 펄스가 완전히 안에 들어 있으므로 겹치는 길이는 1입니다.
    - &#8203;$$ \frac{1}{2} \lt \omega \lt \frac{3}{2} $$ : 왼쪽 끝 $$ \omega - \frac{1}{2} $$ 부터 1까지 겹치므로 길이는 $$ \frac{3}{2} - \omega $$ 입니다.
    - &#8203;$$ \omega \gt \frac{3}{2} $$ : 완전히 벗어나서 겹치지 않습니다.

<br>

- $$ X(j\omega) = \frac{1}{2\pi} \times \begin{cases} 1, & \vert \omega\vert \lt \frac{1}{2} \\ \frac{3}{2} - \vert \omega\vert , & \frac{1}{2} \lt \vert \omega\vert \lt \frac{3}{2} \\ 0, & \vert \omega\vert \gt \frac{3}{2} \end{cases} \tag{55} $$

<br>

## **정리표**

<br>

#### **성질**

<br>

| 성질 | 신호 | 푸리에 변환 |
|---|---|---|
| 선형성 | $$ ax(t) + by(t) $$ | $$ aX(j\omega) + bY(j\omega) $$ |
| 시간 이동 | $$ x(t - t_{0}) $$ | $$ e^{-j\omega t_{0}} X(j\omega) $$ |
| 주파수 이동 | $$ e^{j\omega_{0}t} x(t) $$ | $$ X(j(\omega - \omega_{0})) $$ |
| 켤레 | $$ x^{*}(t) $$ | $$ X^{*}(-j\omega) $$ |
| time scaling | $$ x(at) $$ | $$ \frac{1}{\vert a\vert } X\left( \frac{j\omega}{a} \right) $$ |
| 컨볼루션 | $$ x(t) * y(t) $$ | $$ X(j\omega) \, Y(j\omega) $$ |
| 곱셈 | $$ x(t) \, y(t) $$ | $$ \frac{1}{2\pi} X(j\omega) * Y(j\omega) $$ |
| 미분 | $$ \frac{dx(t)}{dt} $$ | $$ j\omega X(j\omega) $$ |
| 적분 | $$ \int_{-\infty}^{t} x(\tau) d\tau $$ | $$ \frac{1}{j\omega} X(j\omega) + \pi X(j0) \delta(\omega) $$ |
| 주파수 미분 | $$ t \, x(t) $$ | $$ j \frac{dX(j\omega)}{d\omega} $$ |

<br>

#### **변환 쌍**

<br>

| 신호 | 푸리에 변환 |
|---|---|
| $$ \delta(t) $$ | $$ 1 $$ |
| $$ \delta(t - t_{0}) $$ | $$ e^{-j\omega t_{0}} $$ |
| $$ 1 $$ | $$ 2\pi \, \delta(\omega) $$ |
| $$ u(t) $$ | $$ \frac{1}{j\omega} + \pi \, \delta(\omega) $$ |
| $$ e^{j\omega_{0}t} $$ | $$ 2\pi \, \delta(\omega - \omega_{0}) $$ |
| $$ \cos{(\omega_{0}t)} $$ | $$ \pi [ \delta(\omega - \omega_{0}) + \delta(\omega + \omega_{0}) ] $$ |
| $$ \sin{(\omega_{0}t)} $$ | $$ \frac{\pi}{j} [ \delta(\omega - \omega_{0}) - \delta(\omega + \omega_{0}) ] $$ |
| $$ \sum_{n} \delta(t - nT) $$ | $$ \frac{2\pi}{T} \sum_{k} \delta(\omega - \frac{2\pi k}{T}) $$ |
| $$ e^{-at} u(t), \ \text{Re}\{a\} \gt 0 $$ | $$ \frac{1}{a + j\omega} $$ |
| $$ \frac{t^{n-1}}{(n-1)!} e^{-at} u(t), \ \text{Re}\{a\} \gt 0 $$ | $$ \frac{1}{(a + j\omega)^{n}} $$ |
| $$ e^{-a\vert t\vert }, \ \text{Re}\{a\} \gt 0 $$ | $$ \frac{2a}{a^{2} + \omega^{2}} $$ |
| 사각 펄스 ( $$ \vert t\vert \lt T_{1} $$ ) | $$ \frac{2\sin{(\omega T_{1})}}{\omega} $$ |
| $$ \frac{\sin{(Wt)}}{\pi t} $$ | 사각 펄스 ( $$ \vert \omega\vert \lt W $$ ) |

<br>

## **미분방정식으로 표현된 시스템**

<br>

#### **미분방정식이 나눗셈이 됩니다**

<br>

- 선형 상수 계수 미분방정식의 양변을 푸리에 변환하면, 미분할 때마다 $$ j\omega $$ 가 곱해지므로 미분이 모두 사라집니다.

<br>

- $$ \sum_{k=0}^{N} a_{k} \frac{d^{k}y(t)}{dt^{k}} = \sum_{k=0}^{M} b_{k} \frac{d^{k}x(t)}{dt^{k}} \quad \leftrightarrow \quad \sum_{k=0}^{N} a_{k}(j\omega)^{k} \, Y(j\omega) = \sum_{k=0}^{M} b_{k}(j\omega)^{k} \, X(j\omega) \tag{56} $$

- $$ H(j\omega) = \frac{Y(j\omega)}{X(j\omega)} = \frac{\sum_{k=0}^{M} b_{k}(j\omega)^{k}}{\sum_{k=0}^{N} a_{k}(j\omega)^{k}} \tag{57} $$

<br>

- 방정식의 계수만 옮겨 적으면 주파수 응답이 됩니다.
- 2장에서는 미분방정식을 풀기 위해 특수해와 동차해를 따로 구하고 초기 조건으로 상수를 정했습니다. 이제는 분수식을 정리하는 문제로 바뀌었습니다. 단, 이 방법은 안정한 시스템이 정지 상태에서 시작하는 경우에 사용합니다. 불안정한 시스템이나 초기 조건이 있는 문제는 [라플라스 변환](https://gaussian37.io/ee-signal-laplace_transform/)으로 다룹니다.

<br>

- **예제** : 정지 상태에서 시작하는 다음 시스템에 $$ x(t) = e^{-t}u(t) $$ 를 넣었을 때 출력을 구해 보겠습니다.

<br>

- $$ \frac{d^{2}y(t)}{dt^{2}} + 4\frac{dy(t)}{dt} + 3y(t) = \frac{dx(t)}{dt} + 2x(t) \tag{58} $$

<br>

- **1단계 (주파수 응답)** : 계수를 옮겨 적고 분모를 인수분해합니다.

<br>

- $$ H(j\omega) = \frac{j\omega + 2}{(j\omega)^{2} + 4j\omega + 3} = \frac{j\omega + 2}{(j\omega + 1)(j\omega + 3)} \tag{59} $$

<br>

- 분모 $$ v^{2} + 4v + 3 $$ 은 더해서 4, 곱해서 3이 되는 두 수 1과 3을 찾아 인수분해하였습니다. 참고로 이 시스템의 임펄스 응답은 $$ H = \frac{1/2}{v + 1} + \frac{1/2}{v + 3} $$ 이므로 $$ h(t) = \frac{1}{2}(e^{-t} + e^{-3t})u(t) $$ 입니다.
- **2단계 (곱하기)** : $$ X(j\omega) = \frac{1}{j\omega + 1} $$ 을 곱하고 부분분수로 나눕니다. 보기 쉽게 $$ v = j\omega $$ 로 쓰겠습니다.

<br>

- $$ Y = \frac{v + 2}{(v + 1)^{2}(v + 3)} = \frac{A}{(v + 1)^{2}} + \frac{B}{v + 1} + \frac{C}{v + 3} \tag{60} $$

<br>

- &#8203;$$ (v + 1) $$ 이 두 번 곱해져 있으면 $$ \frac{1}{(v+1)^{2}} $$ 뿐만 아니라 $$ \frac{1}{v + 1} $$ 항도 함께 필요합니다. 하나만 쓰면 어떤 $$ A $$ 를 골라도 양변을 같게 만들 수 없습니다.
- **3단계 (계수 구하기)** : 양변에 $$ (v+1)^{2} $$ 을 곱하고 $$ v = -1 $$ 을 넣으면 $$ A $$ 만, $$ (v+3) $$ 을 곱하고 $$ v = -3 $$ 을 넣으면 $$ C $$ 만 남습니다.

<br>

- $$ A = \left. \frac{v + 2}{v + 3} \right\vert _{v=-1} = \frac{1}{2}, \qquad C = \left. \frac{v + 2}{(v + 1)^{2}} \right\vert _{v=-3} = -\frac{1}{4} \tag{61} $$

<br>

- &#8203;$$ B $$ 는 $$ (v+1)^{2} $$ 을 곱한 식을 $$ v $$ 로 **한 번 미분한 다음** $$ v = -1 $$ 을 넣으면 구할 수 있습니다. 상수인 $$ A $$ 가 미분으로 사라지기 때문입니다.

<br>

- $$ B = \left. \frac{d}{dv} \left( \frac{v + 2}{v + 3} \right) \right\vert _{v=-1} = \left. \frac{(v + 3) - (v + 2)}{(v + 3)^{2}} \right\vert _{v=-1} = \frac{1}{4} \tag{62} $$

<br>

- 세 값이 맞는지 $$ v = 0 $$ 을 넣어 확인해 보겠습니다. 왼쪽은 $$ \frac{2}{1 \times 3} = \frac{2}{3} $$ , 오른쪽은 $$ \frac{1}{2} + \frac{1}{4} - \frac{1}{4} \cdot \frac{1}{3} = \frac{2}{3} $$ 로 같습니다. 부분분수를 구한 다음에는 이렇게 아무 값이나 하나 넣어 보는 습관을 들이면 좋습니다. 이 방법을 거꾸로 사용하면 미분하지 않고 $$ v = 0 $$ 의 식에서 $$ B $$ 를 구할 수도 있습니다.
- **4단계 (역변환)** : 변환 쌍을 거꾸로 읽습니다.

<br>

- $$ y(t) = \left( \frac{1}{2} t e^{-t} + \frac{1}{4} e^{-t} - \frac{1}{4} e^{-3t} \right) u(t) \tag{63} $$

<br>

- &#8203;$$ t = 0 $$ 을 넣으면 $$ \frac{1}{4} - \frac{1}{4} = 0 $$ 이 되어 정지 상태에서 시작한다는 조건과도 맞습니다.

<br>

## **변환을 구하는 순서**

<br>

- 문제를 만났을 때 어디서부터 시작할지 정리해 보겠습니다.
    - **① 표에 있는 신호인지 확인합니다.** 위에 정리한 열 개 정도의 변환 쌍이면 대부분 해결됩니다.
    - **② 아는 신호를 옮기거나, 늘이거나, 더한 것인지 확인합니다.** 시간 이동, time scaling, 선형성을 사용합니다.
    - **③ $$ t $$ 가 곱해져 있으면** 주파수 미분 성질을, **$$ \cos $$ 이 곱해져 있으면** 변조를 사용합니다.
    - **④ 직선으로 이루어졌으면** 임펄스가 나올 때까지 미분한 다음 $$ j\omega $$ 로 나눕니다.
    - **⑤ 시간 신호가 아는 스펙트럼과 닮았으면** duality를 사용합니다.
    - **⑥ 그래도 안 되면** 식 (7)로 직접 적분합니다.
    - **⑦ 마지막으로** $$ X(j0) $$ 가 신호의 넓이와 같은지, 대칭성이 맞는지 확인합니다.

<br>

## **자주 하는 실수**

<br>

| 실수 | 바르게 이해하기 |
|---|---|
| 역변환에서 $$ \frac{1}{2\pi} $$ 를 빠뜨림 | 식 (6)와 곱셈 성질에는 $$ \frac{1}{2\pi} $$ 가 있습니다. 컨볼루션 성질에는 없습니다. |
| $$ X(j\omega) $$ 의 값을 그 주파수 성분의 크기로 읽음 | 밀도입니다. 구간의 넓이를 구해야 양이 됩니다. |
| $$ u(t) $$ 의 변환을 $$ \frac{1}{j\omega} $$ 라고만 적음 | 평균값 때문에 $$ \pi\delta(\omega) $$ 가 필요합니다. |
| $$ x(2t) $$ 의 스펙트럼이 좁아진다고 생각 | 시간에서 압축하면 주파수에서는 **넓어집니다**. |
| $$ x(2t - 6) $$ 을 6만큼 이동한 것으로 계산 | $$ x(2(t - 3)) $$ 이므로 3만큼 이동한 것입니다. |
| $$ e^{at}u(t) $$ ( $$ a \gt 0 $$ )에 공식을 적용 | 적분이 발산하므로 푸리에 변환이 없습니다. |
| 지연된 신호의 크기 스펙트럼이 바뀐다고 생각 | 위상만 바뀝니다. |
| $$ \text{sinc} $$ 의 정의를 확인하지 않음 | $$ \frac{\sin{\theta}}{\theta} $$ 로 정의하는 책도 있습니다. |

<br>

## **자주 묻는 질문**

<br>

- **Q. 푸리에 급수의 계수는 숫자인데 푸리에 변환은 왜 함수인가요?**
- 주기 신호에는 기본 주파수의 정수배만 들어 있으므로 번호를 붙여 하나씩 셀 수 있습니다. 주기가 없는 신호에는 모든 주파수가 빈틈없이 들어 있어서 셀 수 없습니다. 그래서 목록 대신 연속된 곡선으로 나타냅니다. 학생 수는 셀 수 있지만 물의 양은 재야 하는 것과 같은 차이입니다.

<br>

- **Q. 스펙트럼 값이 복소수라면 그래프는 어떻게 그리나요?**
- 크기와 위상 두 장으로 나누어 그립니다. 필터의 성능이나 신호의 성분을 볼 때는 주로 크기만 봅니다. 신호의 모양이나 도착 시각이 중요할 때는 위상도 함께 확인합니다.

<br>

- **Q. 임펄스 함수가 자꾸 나오는데 실제로 존재하는 신호인가요?**
- 정확한 임펄스는 만들 수 없습니다. 하지만 시스템이 반응하는 시간보다 훨씬 짧은 펄스는 임펄스와 구별할 수 없습니다. 망치로 종을 한 번 치는 것이 그런 예입니다. 주파수 쪽의 임펄스는 "정확히 한 주파수에 모든 것이 모여 있다"는 뜻의 기호로 이해하면 됩니다.

<br>

- **Q. 변환 쌍을 모두 외워야 하나요?**
- 다섯 개면 충분합니다. 임펄스, 지수 신호, 사각 펄스, 상수, 정현파입니다. 나머지는 성질을 이용해 몇 줄이면 만들 수 있습니다. 외우는 것보다 "좁으면 넓어진다", "늦추면 회전한다", "곱하면 컨볼루션된다"는 세 가지 감각을 익히는 것이 훨씬 오래 갑니다.

<br>

- **Q. $$ H(j\omega) $$ 와 $$ h(t) $$ 중에 무엇이 진짜 시스템인가요?**
- 같은 시스템을 다른 언어로 적은 것입니다. 하나를 알면 다른 하나를 정확히 계산할 수 있습니다. 갑작스러운 입력에 어떻게 반응하는지 궁금하면 $$ h(t) $$ 를, 계속되는 진동에 어떻게 반응하는지 궁금하면 $$ H(j\omega) $$ 를 보면 됩니다.

<br>

## **정리**

<br>

- ① 주기를 무한대로 보내면 푸리에 급수는 푸리에 변환이 됩니다. 스펙트럼은 주파수별 **밀도**입니다.
- ② 시간에서 좁은 신호는 주파수에서 넓고, 시간 이동은 위상만 바꿉니다.
- ③ 시간의 컨볼루션은 주파수의 곱셈이고, 시간의 곱셈은 주파수의 컨볼루션입니다.
- ④ 미분은 $$ j\omega $$ 곱하기가 되므로 미분방정식을 대수식으로 풀 수 있습니다.

<br>

- 다음 글인 [이산 시간 푸리에 변환](https://gaussian37.io/ee-signal-dtft/)에서는 같은 생각을 이산 시간 신호에 적용하고, 스펙트럼이 $$ 2\pi $$ 마다 반복되는 특징을 알아보겠습니다.

<br>

## **확인 문제**

<br>

- 먼저 직접 풀어 본 다음 `풀이 보기`를 눌러 확인해 보시기 바랍니다.

<br>

- **문제 1.** $$ x(t) = e^{-2(t-1)} u(t - 1) $$ 의 푸리에 변환을 구해 보세요.

<details markdown="1">
<summary>풀이 보기</summary>

- 풀이 : $$ e^{-2t}u(t) $$ 를 1만큼 지연시킨 신호이므로 $$ X(j\omega) = \frac{e^{-j\omega}}{2 + j\omega} $$ 입니다.

</details>

<br>

- **문제 2.** $$ x(t) = e^{-2\vert t\vert } $$ 의 에너지 $$ \int \vert x(t)\vert ^{2} dt $$ 를 시간에서 계산하고, 파스발 정리를 이용하여 $$ \int_{-\infty}^{\infty} \frac{d\omega}{(4 + \omega^{2})^{2}} $$ 의 값을 구해 보세요.

<details markdown="1">
<summary>풀이 보기</summary>

- 풀이 : 시간에서 $$ 2\int_{0}^{\infty} e^{-4t} dt = \frac{1}{2} $$ 입니다. $$ X(j\omega) = \frac{4}{4 + \omega^{2}} $$ 이므로 $$ \frac{1}{2\pi} \int \frac{16}{(4+\omega^{2})^{2}} d\omega = \frac{1}{2} $$ 이고, 구하는 값은 $$ \frac{\pi}{16} $$ 입니다.

</details>

<br>

- **문제 3.** $$ \vert \omega\vert \lt 10 $$ 만 통과시키는 이상적인 저역 통과 필터에 $$ x(t) = \cos{(3t)} + \cos{(20t)} $$ 를 넣으면 출력은 무엇일까요?

<details markdown="1">
<summary>풀이 보기</summary>

- 풀이 : 스펙트럼은 $$ \pm 3 $$ 과 $$ \pm 20 $$ 의 임펄스입니다. $$ \pm 20 $$ 은 제거되므로 $$ y(t) = \cos{(3t)} $$ 입니다.

</details>

<br>

- **문제 4.** 어떤 신호를 시간에서 3배로 늘리면 ( $$ x(t/3) $$ ) 스펙트럼은 어떻게 될까요?

<details markdown="1">
<summary>풀이 보기</summary>

- 풀이 : $$ a = \frac{1}{3} $$ 이므로 $$ 3X(j3\omega) $$ 입니다. 폭은 $$ \frac{1}{3} $$ 로 좁아지고 높이는 3배가 됩니다.

</details>

<br>

- **문제 5.** $$ \frac{dy(t)}{dt} + 2y(t) = x(t) $$ 인 시스템의 주파수 응답과 임펄스 응답을 구해 보세요.

<details markdown="1">
<summary>풀이 보기</summary>

- 풀이 : $$ H(j\omega) = \frac{1}{j\omega + 2} $$ 이므로 $$ h(t) = e^{-2t}u(t) $$ 입니다.

</details>

<br>

- **문제 6.** $$ x(t) = 3\delta(t) + 2\delta(t - 4) $$ 의 푸리에 변환을 구하고, $$ \omega = 0 $$ 과 $$ \omega = \frac{\pi}{4} $$ 에서의 크기를 비교해 보세요.

<details markdown="1">
<summary>풀이 보기</summary>

- 풀이 : $$ X(j\omega) = 3 + 2e^{-j4\omega} $$ 입니다. $$ \omega = 0 $$ 에서는 $$ 3 + 2 = 5 $$ , $$ \omega = \frac{\pi}{4} $$ 에서는 $$ e^{-j\pi} = -1 $$ 이므로 $$ 3 - 2 = 1 $$ 입니다. 직접 온 소리와 4초 늦게 온 메아리가 어떤 주파수에서는 더해지고 어떤 주파수에서는 상쇄되는 모습입니다. 방 안의 위치에 따라 특정 음이 크거나 작게 들리는 이유입니다.

</details>

<br>

- **문제 7.** $$ 1 \lt t \lt 5 $$ 에서 2이고 나머지는 0인 펄스의 푸리에 변환을 구해 보세요.

<details markdown="1">
<summary>풀이 보기</summary>

- 풀이 : 중심이 3, 절반 폭이 $$ T_{1} = 2 $$ , 높이가 2인 사각 펄스입니다. $$ X(j\omega) = e^{-j3\omega} \cdot 2 \cdot \frac{2\sin{(2\omega)}}{\omega} = \frac{4\sin{(2\omega)}}{\omega}e^{-j3\omega} $$ 입니다. $$ \omega \to 0 $$ 이면 8이고, 넓이 $$ 4 \times 2 = 8 $$ 과 같습니다.

</details>

<br>

- **문제 8.** $$ x(t) = e^{-t}\cos{(10t)} \, u(t) $$ 의 푸리에 변환을 변조 성질로 구해 보세요.

<details markdown="1">
<summary>풀이 보기</summary>

- 풀이 : $$ e^{-t}u(t) \leftrightarrow \frac{1}{1 + j\omega} $$ 를 $$ \pm 10 $$ 으로 옮기고 절반씩 더하면 $$ \frac{1}{2}\left[ \frac{1}{1 + j(\omega - 10)} + \frac{1}{1 + j(\omega + 10)} \right] $$ 입니다. 통분하면 $$ \frac{1 + j\omega}{(1 + j\omega)^{2} + 100} $$ 입니다. 스펙트럼은 $$ \omega = \pm 10 $$ 근처에 peak가 있습니다.

</details>

<br>

- **문제 9.** $$ x(2t - 6) $$ 의 변환을 $$ X(j\omega) $$ 로 나타내 보세요.

<details markdown="1">
<summary>풀이 보기</summary>

- 풀이 : $$ x(2(t - 3)) $$ 이므로 먼저 $$ x(2t) \leftrightarrow \frac{1}{2}X(\frac{j\omega}{2}) $$ 이고, 3만큼 지연시키면 $$ \frac{1}{2}e^{-j3\omega}X(\frac{j\omega}{2}) $$ 입니다.

</details>

<br>

- **문제 10.** $$ H(j\omega) = \frac{1}{j\omega + 3} $$ 인 시스템에 어떤 입력을 넣었더니 출력이 $$ y(t) = (e^{-3t} - e^{-4t})u(t) $$ 였습니다. 입력을 구해 보세요.

<details markdown="1">
<summary>풀이 보기</summary>

- 풀이 : $$ Y(j\omega) = \frac{1}{3 + j\omega} - \frac{1}{4 + j\omega} = \frac{1}{(3 + j\omega)(4 + j\omega)} $$ 입니다. $$ X = \frac{Y}{H} = \frac{1}{4 + j\omega} $$ 이므로 $$ x(t) = e^{-4t}u(t) $$ 입니다. 컨볼루션을 거꾸로 푸는 어려운 문제가 나눗셈이 되었습니다.

</details>

<br>

- **문제 11.** $$ \int_{-\infty}^{\infty} \left( \frac{\sin{t}}{\pi t} \right)^{2} dt $$ 의 값을 파스발 정리로 구해 보세요.

<details markdown="1">
<summary>풀이 보기</summary>

- 풀이 : $$ \frac{\sin{t}}{\pi t} $$ 의 스펙트럼은 $$ \vert \omega\vert \lt 1 $$ 에서 1입니다. 따라서 $$ \frac{1}{2\pi} \int_{-1}^{1} 1 \, d\omega = \frac{1}{\pi} $$ 입니다. 시간에서 직접 적분하는 것보다 훨씬 간단합니다.

</details>

<br>

- **문제 12.** $$ \vert t\vert \lt 2 $$ 에서 $$ 1 - \frac{\vert t\vert }{2} $$ 인 삼각 펄스의 변환을 구해 보세요.

<details markdown="1">
<summary>풀이 보기</summary>

- 풀이 : $$ \vert t\vert \lt 1 $$ 에서 1인 사각 펄스를 자기 자신과 컨볼루션하면 폭이 4, 높이가 2인 삼각형이므로 구하려는 신호는 그 절반입니다. 따라서 $$ X(j\omega) = \frac{1}{2}\left( \frac{2\sin{\omega}}{\omega} \right)^{2} = \frac{2\sin^{2}{\omega}}{\omega^{2}} $$ 입니다. $$ \omega \to 0 $$ 이면 2이고, 삼각형의 넓이 $$ \frac{1}{2} \times 4 \times 1 = 2 $$ 와 같습니다.

</details>

<br>

- **문제 13.** 실수 신호의 스펙트럼이 $$ \omega = 5 $$ 에서 $$ 2 - 3j $$ 라면 $$ \omega = -5 $$ 에서는 얼마일까요?

<details markdown="1">
<summary>풀이 보기</summary>

- 풀이 : 켤레 대칭이므로 $$ 2 + 3j $$ 입니다. 크기는 둘 다 $$ \sqrt{13} $$ 이고 위상은 부호가 반대입니다.

</details>

<br>

- **문제 14.** $$ x(t) = e^{-t^{2}/8} $$ 의 변환을 구해 보세요.

<details markdown="1">
<summary>풀이 보기</summary>

- 풀이 : $$ e^{-t^{2}/2\sigma^{2}} $$ 에서 $$ \sigma = 2 $$ 입니다. 식 (40)에 time scaling을 적용하면 $$ 2\sqrt{2\pi} \, e^{-2\omega^{2}} $$ 입니다.

</details>

<br>

[Signal and System 목차](https://gaussian37.io/ee-signal-table/)

<br>
