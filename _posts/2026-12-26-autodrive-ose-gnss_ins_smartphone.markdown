---
layout: post
title: 스마트폰 IMU와 GNSS로 만드는 GNSS/INS 결합 항법
date: 2026-12-26 00:00:00
img: autodrive/ose/gnss_ins_smartphone/0.png
categories: [autodrive-ose] 
tags: [GNSS, INS, IMU, GNSS/INS, 센서 퓨전, sensor fusion, error-state kalman filter, ESKF, EKF, 확장 칼만 필터, ZUPT, NHC, 측위] # add tag
summary: 스마트폰 한 대로 기록한 19분 주행 데이터로 IMU 적분부터 Error-State EKF까지 유도하고, GNSS만 / IMU만 / GNSS + IMU 세 가지 결과를 비교합니다.
description: 스마트폰 한 대로 기록한 19분 주행 데이터로 IMU 적분부터 Error-State EKF까지 유도하고, GNSS만 / IMU만 / GNSS + IMU 세 가지 결과를 비교합니다.
---

<br>

[Optimal State Estimation 글 목차](https://gaussian37.io/autodrive-ose-table/)

<br>

- 사전 지식 : [선형 칼만 필터의 원리 이해](https://gaussian37.io/ad-ose-lkf_basic/), [회전 변환 행렬](https://gaussian37.io/math-la-rotation_matrix/), [로드리게스 회전](https://gaussian37.io/vision-concept-axis_angle_rotation/)
- 참조 : Joan Solà, [Quaternion kinematics for the error-state Kalman filter](https://arxiv.org/abs/1711.02508)
- 참조 : G. Dissanayake et al., [The aiding of a low-cost strapdown inertial measurement unit using vehicle model constraints for land vehicle applications](https://doi.org/10.1109/70.964672)

<br>

- 이번 글에서는 스마트폰의 `IMU`(자이로, 가속도계)와 `GNSS`를 **Error-State EKF**로 결합하여 위치와 heading을 구하는 `GNSS/INS` 결합 항법을 처음부터 끝까지 알아보도록 하겠습니다.
- IMU 측정값을 어떻게 적분해서 자세, 속도, 위치를 만드는지, 그 오차가 왜 그렇게 빨리 커지는지, 그리고 GNSS로 어떻게 바로잡는지를 수식으로 유도하고 실제 주행 데이터로 확인합니다.
- 사용한 데이터는 스마트폰 한 대로 기록한 19분, 5.6 km 주행입니다. IMU는 약 480 Hz, GNSS는 1 Hz이고 터널 1곳을 지납니다.
- 결론을 먼저 말하면 다음과 같습니다.
    - IMU만 적분한 위치는 정차 중 속도가 0이라는 조건(`ZUPT`)과 아래의 `NHC`를 모두 사용해도 도착할 때 약 1 km 벗어났습니다.
    - GNSS + IMU는 GNSS가 29초 동안 끊긴 터널을 지나 출구에서 4.0 m 차이로 도착했습니다.
    - 이 터널에서 오차를 가장 많이 줄인 것은 차가 옆으로 미끄러지지 않는다는 조건인 `NHC(Non-Holonomic Constraint)`였습니다.

<br>

## **목차**

<br>

- ### [1. 왜 GNSS와 IMU를 합칠까?](#1-왜-gnss와-imu를-합칠까-1)
- ### [2. 실험 구성과 데이터](#2-실험-구성과-데이터-1)
- ### [3. 좌표계와 기호](#3-좌표계와-기호-1)
- ### [4. IMU Measurement Model](#4-imu-measurement-model-1)
- ### [5. 자세 적분](#5-자세-적분-1)
- ### [6. 속도와 위치 적분](#6-속도와-위치-적분-1)
- ### [7. Initial Alignment](#7-initial-alignment-1)
- ### [8. Error-State EKF](#8-error-state-ekf-1)
- ### [9. Measurement Update](#9-measurement-update-1)
- ### [10. 전체 흐름과 코드](#10-전체-흐름과-코드-1)
- ### [11. 결과 비교](#11-결과-비교-1)
- ### [12. 정리와 한계](#12-정리와-한계-1)
- ### [13. 기호 정리](#13-기호-정리-1)

<br>

## **1. 왜 GNSS와 IMU를 합칠까?**

<br>

- GNSS와 IMU는 장단점이 반대입니다. GNSS는 느리고 값이 튀지만 오차가 쌓이지 않습니다. IMU는 빠르고 매끄럽지만 적분하는 순간부터 오차가 쌓입니다.

<br>

| 항목 | GNSS (스마트폰) | IMU (스마트폰) |
|---|---|---|
| 주기 | 1 Hz | 약 480 Hz (이 글에서는 100 Hz로 평균) |
| 측정하는 것 | 위치, 속력, bearing | 각속도, specific force |
| 짧은 시간 | 수 m씩 튐 | 매끄럽고 정확함 |
| 긴 시간 | 오차가 쌓이지 않음 | 적분 오차가 계속 커짐 |
| 약점 | 터널, 고층 건물 사이, 정차 중 bearing | bias와 drift |

<br>

- 그래서 둘을 단순히 평균 내지 않고, IMU로 상태를 밀고 나가다가(prediction) GNSS가 들어올 때마다 바로잡는(update) 구조로 합칩니다. 칼만 필터의 prediction, update 구조와 같습니다.
- Update할 때는 위치뿐 아니라 IMU의 bias까지 같이 추정합니다. 따라서 GNSS가 있는 동안 배운 bias를 GNSS가 끊긴 구간에서 사용할 수 있습니다.

<br>

- 눈을 감고 걷다가 가끔 눈을 뜨는 것과 비슷합니다.
    - 눈을 감고 걸어도 몸이 느끼는 회전과 가속으로 대충 어디쯤 왔는지 추측할 수 있습니다. 이것이 IMU 적분(INS)입니다.
    - 가끔 눈을 떠서 주변을 보면 위치를 바로잡을 수 있습니다. 이것이 GNSS입니다.
    - 눈을 뜰 때마다 "내 보폭이 생각보다 짧구나"처럼 버릇까지 깨닫는다면 다음에 눈을 감았을 때 덜 틀립니다. 이 버릇이 IMU의 bias입니다.

<br>

- 이 글에서는 같은 데이터로 세 가지 방식을 비교합니다.
    - **GNSS만** : 스마트폰의 GNSS 측위를 그대로 잇습니다.
    - **IMU만** : 출발 위치, 출발 자세, 폰의 mounting angle만 주고 그 뒤로는 GNSS를 사용하지 않습니다.
    - **GNSS + IMU** : 두 센서를 Error-State EKF로 결합합니다.

<br>

- 본문에 계속 나오는 용어를 먼저 정리하겠습니다.

<br>

| 용어 | 뜻 | 비유 |
|---|---|---|
| GNSS | GPS를 포함한 위성 측위 시스템 전체 | 하늘에서 알려 주는 "지금 여기 있다" |
| IMU | 자이로와 가속도계를 묶은 관성 측정 장치 | 눈을 감고도 느끼는 몸의 움직임 |
| 자이로 | 얼마나 빠르게 도는지(각속도)를 재는 센서 | 회전의자에서 느끼는 도는 속도 |
| 가속도계 | 단위 질량당 밀리는 힘(specific force)을 재는 센서 | 급출발할 때 등이 눌리는 느낌 |
| INS | IMU를 적분해 자세, 속도, 위치를 구하는 방법 | 눈 감고 위치 추측하기 |
| Bias | 가만히 있어도 0이 아닌 값을 내는 치우침 | 영점이 안 맞는 체중계 |
| 노이즈 | 측정할 때마다 무작위로 흔들리는 값 | 체중계 바늘의 떨림 |
| 자세 | 물체가 향한 방향과 기울기 (roll, pitch, yaw) | 비행기의 기울기와 기수 방향 |
| Heading | 북쪽을 기준으로 차가 향한 방향 | 나침반이 가리키는 방향 |

<br>

## **2. 실험 구성과 데이터**

<br>

- 추가 장비 없이 스마트폰 한 대만 사용했습니다. 폰은 차량 기어 앞 트레이에 화면이 위로 오게 눕혔고, 안드로이드의 `Sensor Logger` 앱으로 모든 센서를 CSV로 기록했습니다.
- 모든 센서가 폰 하나의 시계로 기록되므로 장비 사이의 시간 동기화가 필요 없습니다. 센서가 한 몸체 안에 있어 센서 사이의 거리(lever arm)도 무시할 수 있습니다.
- 주행은 출발 전 64초 정차 후 약 18분 주행이며 최고 속력은 55 km/h입니다. 녹화 끝 10초는 폰을 손으로 집는 구간이라 잘라냈습니다.

<br>

| 파일 | 내용 | 실제 주기 | 용도 |
|---|---|---|---|
| GyroscopeUncalibrated.csv | 보정 전 각속도 (rad/s) | 478.7 Hz | 자세 적분 |
| AccelerometerUncalibrated.csv | 보정 전 specific force, 중력 포함 (m/s²) | 478.7 Hz | 속도, 위치 적분 |
| Location.csv | 위도, 경도, 고도, 속력, bearing, 각 정확도 | 1 Hz | GNSS update |
| Gyroscope.csv | 안드로이드가 bias를 뺀 각속도 | 478.7 Hz | 비교용 |

<br>

- `보정 전(Uncalibrated)` 값은 안드로이드가 bias를 빼기 전의 값입니다. 이 글은 bias를 직접 추정하는 과정을 보여 주기 위해 보정 전 값을 사용합니다.
- `Accelerometer.csv`는 중력을 뺀 값이므로 INS에 사용할 수 없습니다. 반드시 중력이 포함된 값을 사용해야 합니다. 이유는 4장에서 알아보겠습니다.
- 480 Hz 원본은 10 ms 구간별로 평균해서 100 Hz로 사용했습니다. 평균은 low-pass filter 역할을 하므로 빠른 진동은 줄고 수 Hz 이하인 차의 움직임은 남습니다. Low-pass filter는 [이 글](https://gaussian37.io/autodrive-ose-low_pass_filter/)을 참조하시기 바랍니다.
- GNSS는 폰이 함께 주는 수평 정확도 `horizontalAccuracy`가 10.5 m 이하인 측위만 사용했습니다. 1,170개 중 1,116개가 남았습니다.
    - 수평 정확도는 실제 위치가 이 반지름 안에 있을 확률이 약 68%라는 뜻의 추정치입니다. 실제 오차가 아니라 폰이 스스로 매긴 값입니다.
    - 터널 안에서 폰은 정확도 값을 초당 약 5 m씩 키우며 위치를 스스로 채웁니다. 위성으로 측위한 값이 아니므로 위 기준으로 제외했습니다.

<br>

## **3. 좌표계와 기호**

<br>

- IMU 계산에서 가장 헷갈리는 부분은 **이 벡터가 어느 좌표계에서 표현되었는가**입니다. IMU는 폰을 기준으로 측정하고, 우리가 원하는 위치는 땅 기준입니다.

<br>

| 기호 | 좌표계 | 축 방향 |
|---|---|---|
| $$ n $$ | navigation frame (ENU) | x 동쪽(E), y 북쪽(N), z 위(U) |
| $$ b $$ | body frame (폰) | x 화면 오른쪽, y 화면 위쪽, z 화면 밖 |
| $$ v $$ | vehicle frame | x 전방, y 왼쪽, z 위 |

<br>

- Navigation frame의 원점은 첫 GNSS 측위 지점입니다. Vehicle frame은 9장에서 NHC를 적용할 때 필요합니다.

<br>

#### **위경도를 미터로 바꾸기**

<br>

- IMU는 m, m/s 단위로 적분하므로 GNSS의 위도 $$ \varphi $$와 경도 $$ \lambda $$도 기준점 $$ (\varphi_{0}, \lambda_{0}) $$에서 떨어진 동쪽 거리 $$ p_{E} $$와 북쪽 거리 $$ p_{N} $$으로 바꿔야 합니다. 한 단계씩 유도해 보겠습니다.

<br>

- **① 원의 호 길이** : 반지름이 $$ R $$인 원에서 중심각이 $$ \theta $$인 호의 길이는 반지름과 라디안 각도의 곱입니다. 위경도는 도(°) 단위이므로 $$ \pi/180 $$을 곱해 라디안으로 바꿉니다.

<br>

- $$ s = R \, \theta_{\text{rad}} = R \, \theta_{\text{deg}} \, \frac{\pi}{180} \tag{1} $$

<br>

- **② 북쪽 거리** : 같은 경도를 따라 남북으로 움직이면 지구 중심을 지나는 큰 원 위를 움직입니다. 지구를 구로 보면 이 원의 반지름은 $$ R $$이고, 위도의 차이가 곧 중심각입니다.

<br>

- $$ p_{N} = R \, (\varphi - \varphi_{0}) \, \frac{\pi}{180} \tag{2} $$

<br>

- **③ 동쪽 거리** : 같은 위도를 따라 동서로 움직이면 자전축을 중심으로 하는 작은 원 위를 움직입니다. 지구 중심에서 위도 $$ \varphi $$ 지점까지의 거리가 $$ R $$이고 적도면과의 각도가 $$ \varphi $$이므로, 이 작은 원의 반지름은 직각삼각형의 밑변인 $$ R \cos\varphi $$입니다. 적도에서는 $$ R $$, 극에서는 0이 됩니다.

<br>

- $$ p_{E} = R \cos\varphi \, (\lambda - \lambda_{0}) \, \frac{\pi}{180} \tag{3} $$

<br>

- **④ 타원체 반영** : 실제 지구는 적도 쪽이 불룩한 타원체라서 남북으로 휘어진 정도와 동서로 휘어진 정도가 다릅니다. 그래서 식 (2)의 $$ R $$에는 남북 방향 radius of curvature $$ M $$을, 식 (3)의 $$ R $$에는 동서 방향 radius of curvature $$ N $$을 넣습니다. $$ a $$는 WGS84 타원체의 적도 반지름, $$ e $$는 eccentricity입니다.

<br>

- $$ M(\varphi_{0}) = \frac{a(1 - e^{2})}{(1 - e^{2}\sin^{2}\varphi_{0})^{3/2}}, \qquad N(\varphi_{0}) = \frac{a}{\sqrt{1 - e^{2}\sin^{2}\varphi_{0}}} \tag{4} $$

<br>

- Radius of curvature와 $$ \cos\varphi $$를 기준점의 값으로 고정하면 이 글에서 사용한 변환식이 됩니다.

<br>

- $$ \begin{aligned} p_{E} &= N(\varphi_{0}) \cos\varphi_{0} \, (\lambda - \lambda_{0}) \, \frac{\pi}{180} \\ p_{N} &= M(\varphi_{0}) \, (\varphi - \varphi_{0}) \, \frac{\pi}{180} \end{aligned} \tag{5} $$

<br>

- 위도 37.5°에서 두 방식의 값을 계산하면 다음과 같습니다. 구로 근사해도 차이는 0.2% 정도입니다.

<br>

| 방식 | 남북 반지름 | 동서 반지름 | 위도 1° | 경도 1° |
|---|---|---|---|---|
| 구로 근사 | 6,371,000 m | 6,371,000 m | 111,195 m | 88,217 m |
| 타원체 (이 글) | 6,359,089 m | 6,386,063 m | 110,987 m | 88,425 m |

<br>

- 식 (5)는 지구를 평면으로 본 근사이므로 오차를 확인해 보겠습니다.
    - $$ \cos\varphi $$를 고정한 오차 : 남북으로 1.2 km 움직이면 $$ \cos\varphi $$는 약 0.014% 변합니다. 동서 1.5 km에서 약 0.2 m입니다.
    - 땅이 휘어진 오차 : 거리 $$ d $$만큼 떨어진 지점은 평면보다 $$ d^{2}/(2R) $$만큼 낮습니다. 1.5 km에서 약 0.18 m입니다.
- 수 km 범위에서는 GNSS 오차보다 훨씬 작으므로 평면으로 보아도 충분합니다.

<br>

#### **회전 행렬**

<br>

- Body frame의 벡터를 navigation frame으로 바꾸는 행렬을 $$ \mathbf{C}_{b}^{n} $$으로 쓰겠습니다. $$ \mathbf{R}_{k} $$는 칼만 필터의 측정 노이즈 공분산으로 사용하므로 회전에는 $$ \mathbf{C} $$를 사용합니다.

<br>

- $$ \mathbf{v}^{n} = \mathbf{C}_{b}^{n} \, \mathbf{v}^{b}, \qquad \mathbf{C}_{n}^{b} = (\mathbf{C}_{b}^{n})^{-1} = (\mathbf{C}_{b}^{n})^{\top} \tag{6} $$

<br>

- 행렬의 각 열은 폰의 x, y, z축을 navigation frame에서 본 방향입니다. 폰의 x축 $$ [1, 0, 0]^{\top} $$을 곱하면 첫 번째 열만 남기 때문입니다.
- 역행렬이 전치 행렬과 같은 이유는 세 축이 서로 수직이고 길이가 1이기 때문입니다. $$ \mathbf{C}^{\top}\mathbf{C} $$의 $$ (i, j) $$ 원소는 두 열의 내적이므로 단위 행렬이 됩니다.

<br>

- $$ (\mathbf{C}^{\top}\mathbf{C})_{ij} = \mathbf{c}_{i}^{\top}\mathbf{c}_{j} = \begin{cases} 1 & (i = j) \\ 0 & (i \neq j) \end{cases} \quad\Rightarrow\quad \mathbf{C}^{-1} = \mathbf{C}^{\top} \tag{7} $$

<br>

- 예를 들어 폰이 평평하게 놓여 있고 화면 위쪽(y축)이 동쪽을 향한다고 하겠습니다. 폰이 화면 위쪽으로 밀렸다면 땅 기준으로는 동쪽으로 밀린 것입니다.

<br>

- $$ \mathbf{C}_{b}^{n} = \begin{bmatrix} 0 & 1 & 0 \\ -1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix}, \qquad \mathbf{C}_{b}^{n} \begin{bmatrix} 0 \\ 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 1 \\ 0 \\ 0 \end{bmatrix} \tag{8} $$

<br>

#### **Skew-Symmetric Matrix**

<br>

- 칼만 필터는 모든 식을 행렬 곱으로 다룹니다. 그래서 외적 $$ \mathbf{a} \times \mathbf{b} $$도 행렬 곱 모양으로 바꿔 쓰는 `skew-symmetric matrix`를 사용합니다.

<br>

- $$ [\mathbf{a}]_{\times} = \begin{bmatrix} 0 & -a_{z} & a_{y} \\ a_{z} & 0 & -a_{x} \\ -a_{y} & a_{x} & 0 \end{bmatrix}, \qquad [\mathbf{a}]_{\times}\mathbf{b} = \mathbf{a} \times \mathbf{b} \tag{9} $$

<br>

- 나머지 약속은 다음과 같습니다.
    - 중력은 $$ \mathbf{g}^{n} = [0, 0, -g]^{\top} $$이고 $$ g $$는 standard gravity 9.80665 m/s²를 사용합니다.
    - Heading은 GNSS와 같이 **북쪽에서 시계 방향**으로 잰 각도입니다.
    - Hat $$ \hat{\ } $$은 추정값, prime $$ ' $$은 측정으로 update한 값입니다. Prime이 없으면 예측값입니다.

<br>

## **4. IMU Measurement Model**

<br>

#### **자이로**

<br>

- 자이로는 body frame에서 본 각속도 $$ \boldsymbol{\omega}^{b} $$를 측정합니다. 실제 측정값에는 천천히 변하는 bias $$ \mathbf{b}_{g} $$와 매 샘플 바뀌는 노이즈 $$ \mathbf{n}_{g} $$가 더해집니다.

<br>

- $$ \tilde{\boldsymbol{\omega}}^{b} = \boldsymbol{\omega}^{b} + \mathbf{b}_{g} + \mathbf{n}_{g}, \qquad \dot{\mathbf{b}}_{g} = \mathbf{n}_{bg} \tag{10} $$

<br>

- Tilde가 붙은 값은 센서가 내놓은 값이고, 없는 값은 우리가 모르는 실제 값입니다. 두 번째 식은 bias가 매 순간 조금씩 무작위로 변한다(random walk)는 뜻입니다.
- 즉, 측정값 = 실제 값 + bias + 노이즈입니다. 노이즈는 평균하면 줄어들지만 bias는 아무리 평균해도 남습니다.
- 지구 자전(약 0.004°/s)도 자이로에 잡히지만, 뒤에서 볼 폰의 bias가 수십 배에서 수백 배 크므로 무시합니다.

<br>

#### **가속도계**

<br>

- 가속도계는 이름과 달리 가속도를 직접 재지 않습니다. 가속도에서 중력을 뺀 값인 `specific force`를 잽니다. 그 이유를 유도해 보겠습니다.
- 가속도계 안에는 스프링에 매달린 질량 $$ m $$의 작은 추가 있습니다. 추에는 스프링이 미는 힘 $$ \mathbf{F}_{s} $$와 중력이 작용하므로 뉴턴의 제2법칙은 다음과 같습니다.

<br>

- $$ m \, \mathbf{a} = \mathbf{F}_{s} + m \, \mathbf{g} \quad\Rightarrow\quad \mathbf{f} \equiv \frac{\mathbf{F}_{s}}{m} = \mathbf{a} - \mathbf{g} \tag{11} $$

<br>

- 센서는 스프링이 늘어난 정도, 즉 $$ \mathbf{F}_{s} $$만 잴 수 있습니다. 중력은 추와 센서 케이스를 똑같이 당기므로 스프링을 늘리지 않습니다. 따라서 측정값은 $$ \mathbf{a} - \mathbf{g} $$입니다.
- 이 값을 body frame으로 돌리고 bias와 노이즈를 더하면 가속도계 measurement model이 됩니다.

<br>

- $$ \tilde{\mathbf{f}}^{b} = \mathbf{C}_{n}^{b} \left( \mathbf{a}^{n} - \mathbf{g}^{n} \right) + \mathbf{b}_{a} + \mathbf{n}_{a}, \qquad \dot{\mathbf{b}}_{a} = \mathbf{n}_{ba} \tag{12} $$

<br>

- 엘리베이터 안의 체중계를 생각하면 이해하기 쉽습니다.
    - 멈춰 있을 때 : 체중계는 원래 몸무게를 가리킵니다. 가속도계도 위쪽으로 9.8 m/s²를 냅니다.
    - 위로 출발할 때 : 몸무게가 늘어난 것처럼 보입니다. 가속도계도 9.8보다 큰 값을 냅니다.
    - 자유 낙하할 때 : 체중계도 가속도계도 0을 가리킵니다.
- 따라서 실제 가속도를 얻으려면 중력을 다시 더해야 합니다. 그런데 중력은 항상 땅 기준 아래쪽이므로 **폰의 기울기를 정확히 알아야** 중력을 올바른 방향으로 더할 수 있습니다. 자세 오차가 위치 오차로 번지는 이유가 여기에 있습니다.

<br>

#### **실제 데이터의 bias와 노이즈**

<br>

- 출발 전 정차 구간(2 ~ 60초)에서 구한 평균과 표준편차입니다. 차가 멈춰 있으므로 자이로의 평균이 곧 bias입니다.

<br>

| 센서 | x | y | z | 표준편차 (x, y, z) |
|---|---|---|---|---|
| 자이로 (°/s) | 0.245 | 1.538 | 0.670 | 0.045, 0.062, 0.021 |
| 가속도계 (m/s²) | -0.427 | 1.108 | 9.684 | 0.007, 0.006, 0.012 |

<br>
<center><img src="../assets/img/autodrive/ose/gnss_ins_smartphone/1.png" alt="출발 전 정차 구간의 보정 전 자이로와 안드로이드 보정 후 자이로" style="width: 800px;"/></center>
<br>

- 위 그림에서 실선은 보정 전 자이로이고, 점선은 안드로이드가 bias를 뺀 자이로입니다.
- y축 bias 1.538°/s는 노이즈보다 약 25배 큽니다. 이 값을 빼지 않고 적분하면 폰이 가만히 있어도 1분에 약 92° 돈 것으로 계산됩니다.
- 가속도 평균의 크기는 9.756 m/s²입니다. 위도 37.5°의 normal gravity 약 9.799 m/s²보다 0.04 m/s² 작으며, 이 차이는 가속도계의 bias와 scale factor error에서 옵니다.
- x, y 성분이 0이 아닌 이유는 폰이 수평에서 약 7° 기울어 있기 때문입니다. 7장에서 이 값을 사용해 폰의 기울기를 구합니다.

<br>

## **5. 자세 적분**

<br>

#### **회전 행렬의 미분 방정식**

<br>

- 자이로가 잰 $$ \boldsymbol{\omega}^{b} $$로 $$ \mathbf{C}_{b}^{n} $$이 시간에 따라 어떻게 변하는지 유도해 보겠습니다.
- 폰에 고정된 임의의 벡터 $$ \mathbf{r}^{b} $$를 생각합니다. Body frame에서는 변하지 않지만 navigation frame에서 본 $$ \mathbf{r}^{n} = \mathbf{C}_{b}^{n}\mathbf{r}^{b} $$는 폰과 함께 돕니다. 따라서 미분하면 $$ \mathbf{C}_{b}^{n} $$만 변합니다.

<br>

- $$ \dot{\mathbf{r}}^{n} = \dot{\mathbf{C}}_{b}^{n} \, \mathbf{r}^{b} \tag{13} $$

<br>

- 한편 회전하는 물체에 고정된 벡터의 변화율은 각속도와의 외적입니다. 여기에 두 벡터를 함께 회전하면 외적도 함께 회전한다는 성질 $$ (\mathbf{C}\mathbf{a}) \times (\mathbf{C}\mathbf{b}) = \mathbf{C}(\mathbf{a} \times \mathbf{b}) $$를 사용합니다.

<br>

- $$ \begin{aligned} \dot{\mathbf{r}}^{n} &= \boldsymbol{\omega}^{n} \times \mathbf{r}^{n} \\ &= (\mathbf{C}_{b}^{n}\boldsymbol{\omega}^{b}) \times (\mathbf{C}_{b}^{n}\mathbf{r}^{b}) \\ &= \mathbf{C}_{b}^{n} \, (\boldsymbol{\omega}^{b} \times \mathbf{r}^{b}) \\ &= \mathbf{C}_{b}^{n} \, [\boldsymbol{\omega}^{b}]_{\times} \, \mathbf{r}^{b} \end{aligned} \tag{14} $$

<br>

- 식 (13)과 (14)는 모든 $$ \mathbf{r}^{b} $$에 대해 같으므로 회전 행렬의 미분 방정식을 얻습니다.

<br>

- $$ \dot{\mathbf{C}}_{b}^{n} = \mathbf{C}_{b}^{n} \, [\boldsymbol{\omega}^{b}]_{\times} \tag{15} $$

<br>

- 즉, 자세의 변화율 = 현재 자세 × 자이로가 잰 회전입니다. 자이로는 폰 기준으로 재므로 오른쪽에 곱합니다. 땅 기준 각속도였다면 왼쪽에 곱합니다.

<br>

#### **Exponential Map**

<br>

- 스칼라 미분 방정식 $$ \dot{x} = x a $$의 해는 $$ x(0) e^{a t} $$입니다. 행렬도 한 스텝 $$ \Delta t $$ 동안 $$ \boldsymbol{\omega} $$가 일정하다면 같은 모양입니다.

<br>

- $$ \mathbf{C}(t_{k} + \tau) = \mathbf{C}(t_{k}) \, e^{[\boldsymbol{\omega}]_{\times}\tau}, \qquad e^{\mathbf{A}\tau} = \mathbf{I} + \mathbf{A}\tau + \frac{(\mathbf{A}\tau)^{2}}{2!} + \frac{(\mathbf{A}\tau)^{3}}{3!} + \cdots \tag{16} $$

<br>

- 급수를 항별로 미분하면 $$ \frac{d}{d\tau} e^{\mathbf{A}\tau} = e^{\mathbf{A}\tau}\mathbf{A} $$이므로 식 (15)를 만족합니다. $$ \tau = \Delta t $$를 넣고, 측정값에서 bias 추정치를 뺀 한 스텝의 rotation vector를 $$ \boldsymbol{\phi}_{k} $$라고 하면 자세 적분 식이 됩니다.

<br>

- $$ \begin{aligned} \boldsymbol{\phi}_{k} &= (\tilde{\boldsymbol{\omega}}_{k}^{b} - \hat{\mathbf{b}}_{g}) \, \Delta t \\ \mathbf{C}_{b,k+1}^{n} &= \mathbf{C}_{b,k}^{n} \, \mathrm{Exp}(\boldsymbol{\phi}_{k}), \qquad \mathrm{Exp}(\boldsymbol{\phi}) \equiv e^{[\boldsymbol{\phi}]_{\times}} \end{aligned} \tag{17} $$

<br>

- 즉, 0.01초마다 그동안 돈 각도 $$ \boldsymbol{\phi}_{k} $$를 구해서 현재 자세에 이어 붙이는 것입니다. Rotation vector의 방향은 회전축이고 크기는 회전 각도(라디안)입니다.
- 예를 들어 차가 초당 30°로 돌면 한 스텝에 0.3°씩 돌고, 이를 100번 이어 붙이면 1초 뒤 30°가 됩니다.

<br>

#### **로드리게스 공식**

<br>

- 식 (16)의 무한 급수는 closed form으로 정리할 수 있습니다. 회전축 방향의 단위 벡터를 $$ \mathbf{k} $$, 회전 각도를 $$ \theta $$라고 하면 $$ \boldsymbol{\phi} = \theta\mathbf{k} $$입니다. $$ \mathbf{K} = [\mathbf{k}]_{\times} $$라고 두겠습니다.
- 임의의 벡터 $$ \mathbf{x} $$에 $$ \mathbf{K} $$를 두 번 곱하면 vector triple product가 됩니다.

<br>

- $$ \mathbf{K}^{2}\mathbf{x} = \mathbf{k} \times (\mathbf{k} \times \mathbf{x}) = \mathbf{k}(\mathbf{k}^{\top}\mathbf{x}) - \mathbf{x} \quad\Rightarrow\quad \mathbf{K}^{2} = \mathbf{k}\mathbf{k}^{\top} - \mathbf{I} \tag{18} $$

<br>

- 여기에 $$ \mathbf{K} $$를 한 번 더 곱합니다. $$ \mathbf{K}\mathbf{k} = \mathbf{k} \times \mathbf{k} = \mathbf{0} $$이므로 다음과 같이 됩니다.

<br>

- $$ \mathbf{K}^{3} = \mathbf{K}\mathbf{k}\mathbf{k}^{\top} - \mathbf{K} = -\mathbf{K}, \qquad \mathbf{K}^{4} = -\mathbf{K}^{2}, \qquad \mathbf{K}^{5} = \mathbf{K}, \; \cdots \tag{19} $$

<br>

- 즉, 모든 거듭제곱이 $$ \mathbf{K} $$ 또는 $$ \mathbf{K}^{2} $$로 돌아옵니다. 급수를 두 묶음으로 나누면 각각 $$ \sin\theta $$와 $$ 1 - \cos\theta $$의 테일러 급수입니다.

<br>

- $$ \begin{aligned} e^{\theta\mathbf{K}} &= \mathbf{I} + \theta\mathbf{K} + \frac{\theta^{2}}{2!}\mathbf{K}^{2} + \frac{\theta^{3}}{3!}\mathbf{K}^{3} + \frac{\theta^{4}}{4!}\mathbf{K}^{4} + \cdots \\ &= \mathbf{I} + \left( \theta - \frac{\theta^{3}}{3!} + \cdots \right) \mathbf{K} + \left( \frac{\theta^{2}}{2!} - \frac{\theta^{4}}{4!} + \cdots \right) \mathbf{K}^{2} \\ &= \mathbf{I} + \sin\theta \, \mathbf{K} + (1 - \cos\theta) \, \mathbf{K}^{2} \end{aligned} \tag{20} $$

<br>

- 이 식이 `로드리게스 공식`입니다. 오일러 각으로 유도하는 방법은 [로드리게스 회전](https://gaussian37.io/vision-concept-axis_angle_rotation/) 글을 참조하시기 바랍니다.
- $$ \mathbf{C}_{k+1} = \mathbf{C}_{k}(\mathbf{I} + [\boldsymbol{\phi}]_{\times}) $$로 간단히 적분하지 않는 이유는 $$ \mathbf{I} + [\boldsymbol{\phi}]_{\times} $$가 직교 행렬이 아니기 때문입니다. 11만 번 곱하는 동안 축의 길이와 각도가 일그러집니다.
- Roll, pitch, yaw 각도로 적분하지 않는 이유는 pitch ±90°에서 식이 발산(gimbal lock)하기 때문입니다.

<br>

## **6. 속도와 위치 적분**

<br>

- IMU가 폰에 단단히 붙어 함께 도는 방식을 `strapdown` 항법이라고 합니다. 가속도계 식 (12)를 $$ \mathbf{a}^{n} $$에 대해 풀면 실제 가속도를 얻습니다.

<br>

- $$ \mathbf{a}^{n} = \mathbf{C}_{b}^{n} \left( \tilde{\mathbf{f}}^{b} - \hat{\mathbf{b}}_{a} \right) + \mathbf{g}^{n} \tag{21} $$

<br>

- 이 식은 세 단계로 읽으면 됩니다.
    - ① 가속도계 값에서 bias를 뺍니다.
    - ② 폰 기준 값을 자세 $$ \mathbf{C}_{b}^{n} $$으로 땅 기준으로 돌립니다.
    - ③ 측정할 때 빠져 있던 중력을 더합니다.
- 정지 상태로 검산하면 ②의 결과는 위쪽으로 $$ g $$이고, ③에서 아래쪽으로 $$ g $$를 더하므로 가속도는 0이 됩니다.

<br>

- 위치의 변화율은 속도이고 속도의 변화율은 가속도입니다. 한 스텝 동안 $$ \mathbf{a} $$가 일정하다고 두고 두 번 적분합니다.

<br>

- $$ \begin{aligned} \mathbf{v}(\tau) &= \mathbf{v}_{k} + \int_{0}^{\tau} \mathbf{a} \, ds = \mathbf{v}_{k} + \mathbf{a}\tau \\ \mathbf{p}(\tau) &= \mathbf{p}_{k} + \int_{0}^{\tau} (\mathbf{v}_{k} + \mathbf{a}s) \, ds = \mathbf{p}_{k} + \mathbf{v}_{k}\tau + \frac{1}{2}\mathbf{a}\tau^{2} \end{aligned} \tag{22} $$

<br>

- $$ \tau = \Delta t $$를 넣고 자세 적분까지 합치면 IMU 한 스텝의 계산이 완성됩니다.

<br>

- $$ \begin{aligned} \mathbf{p}_{k+1}^{n} &= \mathbf{p}_{k}^{n} + \mathbf{v}_{k}^{n}\Delta t + \frac{1}{2}\mathbf{a}_{k}^{n}\Delta t^{2} \\ \mathbf{v}_{k+1}^{n} &= \mathbf{v}_{k}^{n} + \mathbf{a}_{k}^{n}\Delta t \\ \mathbf{C}_{b,k+1}^{n} &= \mathbf{C}_{b,k}^{n} \, \mathrm{Exp}\left( (\tilde{\boldsymbol{\omega}}_{k}^{b} - \hat{\mathbf{b}}_{g}) \Delta t \right) \end{aligned} \tag{23} $$

<br>

#### **오차가 커지는 네 가지 경로**

<br>

- 식은 단순하지만 위치는 가속도를 두 번 적분한 값입니다. 따라서 작은 오차도 시간의 거듭제곱으로 불어납니다. 각 오차가 만드는 가짜 가속도 $$ \delta a $$를 구하고 두 번 적분해 보겠습니다.

<br>

- **① 가속도 bias** : 남은 bias $$ \delta b_{a} $$가 그대로 일정한 가짜 가속도가 됩니다.

<br>

- $$ \delta v(t) = \int_{0}^{t} \delta b_{a} \, ds = \delta b_{a} \, t, \qquad \delta p(t) = \int_{0}^{t} \delta b_{a} \, s \, ds = \frac{1}{2} \delta b_{a} \, t^{2} \tag{24} $$

<br>

- **② 기울기 오차** : 자세가 $$ \delta\theta $$만큼 기울면 중력의 일부가 수평 가속도로 새어 들어갑니다. $$ \delta\theta $$가 작으면 $$ \sin\delta\theta \approx \delta\theta $$(라디안)입니다.

<br>

- $$ \delta a = g \sin\delta\theta \approx g \, \delta\theta \quad\Rightarrow\quad \delta p(t) = \frac{1}{2} g \, \delta\theta \, t^{2} \tag{25} $$

<br>

- **③ 자이로 bias** : 남은 bias $$ \delta b_{g} $$ 때문에 기울기 오차가 $$ \delta b_{g} t $$로 계속 커집니다. 적분이 한 번 더 들어가므로 시간의 세제곱이 됩니다.

<br>

- $$ \delta a(t) = g \, \delta b_{g} \, t \quad\Rightarrow\quad \delta v(t) = \frac{1}{2} g \, \delta b_{g} \, t^{2} \quad\Rightarrow\quad \delta p(t) = \frac{1}{6} g \, \delta b_{g} \, t^{3} \tag{26} $$

<br>

- **④ Heading 오차** : heading이 $$ \delta\psi $$ 틀린 채 거리 $$ s $$를 가면 식 (1)의 호 길이만큼 옆으로 밀립니다. 1° 틀리면 1 km에 약 17 m입니다.

<br>

- $$ \delta p \approx s \, \delta\psi \tag{27} $$

<br>

- 식 (24) ~ (26)에 폰에서 있을 만한 크기를 넣으면 다음과 같습니다.

<br>

| 오차 원인 | 가정한 크기 | 10초 뒤 | 60초 뒤 | 5분 뒤 |
|---|---|---|---|---|
| ① 가속도 bias | 0.05 m/s² | 2.5 m | 90 m | 2.3 km |
| ② 기울기 오차 | 1° | 8.6 m | 308 m | 7.7 km |
| ③ 자이로 bias | 0.01°/s | 0.3 m | 62 m | 7.7 km |

<br>

- 시간이 6배(10초 → 60초)가 되면 ①과 ②는 36배, ③은 216배가 됩니다. 폰 IMU는 10초 정도는 수 m 안에서 버티지만 1분이면 수십에서 수백 m가 틀어집니다.
- 따라서 다른 정보로 속도나 위치를 주기적으로 바로잡아야 합니다. 이 역할을 9장의 GNSS, ZUPT, NHC가 나누어 맡습니다.

<br>

## **7. Initial Alignment**

<br>

- 적분을 시작하려면 초기 자세를 알아야 합니다. 이 과정을 `initial alignment`라고 합니다. 정지한 가속도계는 roll과 pitch만 알려 주므로 yaw는 따로 구합니다.

<br>

#### **Roll과 pitch: 중력 방향 맞추기**

<br>

- 정지 상태에서 식 (12)를 평균하면 가속도와 노이즈가 사라지고 중력의 반대 방향만 남습니다. 즉, 측정값의 방향이 body frame에서 본 **위쪽**입니다.

<br>

- $$ \bar{\mathbf{f}}^{b} \approx \mathbf{C}_{n}^{b}(-\mathbf{g}^{n}) = g \, \mathbf{C}_{n}^{b} \begin{bmatrix} 0 \\ 0 \\ 1 \end{bmatrix} \quad\Rightarrow\quad \mathbf{u}^{b} = \frac{\bar{\mathbf{f}}^{b}}{\Vert \bar{\mathbf{f}}^{b} \Vert} \tag{28} $$

<br>

- $$ \mathbf{u}^{b} $$는 $$ \mathbf{C}_{b}^{n} $$의 세 번째 행입니다. 나머지 두 행은 서로 수직이기만 하면 되므로, 폰의 y축 $$ \mathbf{e}_{y} $$와의 외적으로 만듭니다. 이렇게 만든 행렬은 기울기만 맞고 수평 방향은 임의이므로 leveling matrix $$ \mathbf{C}_{\text{lvl}} $$이라고 부르겠습니다.

<br>

- $$ \mathbf{x}_{l} = \frac{\mathbf{e}_{y} \times \mathbf{u}^{b}}{\Vert \mathbf{e}_{y} \times \mathbf{u}^{b} \Vert}, \qquad \mathbf{y}_{l} = \mathbf{u}^{b} \times \mathbf{x}_{l}, \qquad \mathbf{C}_{\text{lvl}} = \begin{bmatrix} \mathbf{x}_{l}^{\top} \\ \mathbf{y}_{l}^{\top} \\ \mathbf{u}^{b\top} \end{bmatrix} \tag{29} $$

<br>

- 검산해 보면 $$ \mathbf{x}_{l} $$과 $$ \mathbf{y}_{l} $$은 $$ \mathbf{u}^{b} $$에 수직이므로 $$ \mathbf{C}_{\text{lvl}}\mathbf{u}^{b} = [0, 0, 1]^{\top} $$입니다. 폰이 잰 위쪽이 땅 기준 위쪽으로 바뀝니다.
- 기울기의 크기는 폰의 z축과 $$ \mathbf{u}^{b} $$ 사이의 각도입니다.

<br>

- $$ \text{기울기} = \arccos \frac{\bar{f}_{z}}{\Vert \bar{\mathbf{f}}^{b} \Vert} \tag{30} $$

<br>

- 이 주행에서는 7.0°였습니다. 같은 구간의 자이로 평균은 초기 bias $$ \hat{\mathbf{b}}_{g} $$로 사용합니다.
- 가속도계 bias는 여기서 알 수 없습니다. 정지 상태에서는 bias와 기울기 오차가 구별되지 않기 때문입니다. 이 값은 주행하면서 EKF가 추정합니다.

<br>

#### **Yaw: GNSS와 IMU의 가속도 방향 맞추기**

<br>

- 수직축으로 돌려도 중력은 그대로이므로 가속도계만으로는 yaw를 알 수 없습니다. 차 안의 magnetometer는 철판 때문에 믿기 어렵고, GNSS bearing은 차의 방향일 뿐 폰이 차 안에서 어느 쪽을 보는지는 알려 주지 않습니다.
- 대신 **출발, 정지, 회전할 때의 수평 가속도**를 사용합니다. 같은 가속도를 GNSS는 땅 기준으로, IMU는 yaw만 모르는 좌표계에서 보므로 두 벡터 사이의 각도가 yaw입니다.

<br>

- GNSS 쪽은 속력 $$ s $$와 bearing $$ \beta $$로 속도를 만들고 1초 간격으로 차분합니다. 평면 벡터를 복소수로 쓰면 다음과 같습니다.

<br>

- $$ v_{E} = s \sin\beta, \qquad v_{N} = s \cos\beta, \qquad a_{j} = \frac{\Delta v_{E} + i \, \Delta v_{N}}{\Delta t_{j}} \tag{31} $$

<br>

- IMU 쪽은 $$ \mathbf{C}_{\text{lvl}} $$에서 시작해 자이로로만 적분한 자세 $$ \mathbf{C}_{\text{rel}} $$로 specific force를 돌리고, 같은 1초 구간에서 평균한 x, y 성분을 $$ b_{j} $$라고 합니다. 중력은 z 성분만 있으므로 수평 성분에서는 specific force와 가속도가 같습니다.

<br>

- $$ b_{j} = \overline{(\mathbf{C}_{\text{rel}}\tilde{\mathbf{f}}^{b})}_{x} + i \, \overline{(\mathbf{C}_{\text{rel}}\tilde{\mathbf{f}}^{b})}_{y} \tag{32} $$

<br>

- 실제 자세와 $$ \mathbf{C}_{\text{rel}} $$은 같은 자이로로 적분하므로 출발점의 yaw $$ \psi_{0} $$만 다릅니다. 즉, $$ \mathbf{C}_{b}^{n} = \mathbf{R}_{z}(\psi_{0})\mathbf{C}_{\text{rel}} $$입니다. 수평 성분만 쓰면 회전 행렬의 곱은 복소수 $$ e^{i\psi_{0}} $$를 곱하는 것과 같습니다.

<br>

- $$ \begin{bmatrix} a_{E} \\ a_{N} \end{bmatrix} = \begin{bmatrix} \cos\psi_{0} & -\sin\psi_{0} \\ \sin\psi_{0} & \cos\psi_{0} \end{bmatrix} \begin{bmatrix} b_{x} \\ b_{y} \end{bmatrix} \quad\Longleftrightarrow\quad a = e^{i\psi_{0}} b \tag{33} $$

<br>

- 따라서 모든 구간에서 $$ a_{j} $$와 $$ e^{i\psi} b_{j} $$의 차이가 가장 작은 $$ \psi $$를 찾습니다. 한 항을 전개해 보겠습니다. Bar는 complex conjugate이고, $$ \vert e^{i\psi} \vert = 1 $$입니다.

<br>

- $$ \begin{aligned} \vert a - e^{i\psi} b \vert^{2} &= (a - e^{i\psi} b)(\bar{a} - e^{-i\psi}\bar{b}) \\ &= \vert a \vert^{2} + \vert b \vert^{2} - e^{i\psi}\bar{a}b - e^{-i\psi}a\bar{b} \\ &= \vert a \vert^{2} + \vert b \vert^{2} - 2 \, \mathrm{Re}\left( e^{i\psi}\bar{a}b \right) \end{aligned} \tag{34} $$

<br>

- 앞의 두 항은 $$ \psi $$와 무관하므로 마지막 항의 합을 가장 크게 만들면 됩니다. $$ S = \sum_{j}\bar{a}_{j}b_{j} = \vert S \vert e^{i\alpha} $$로 쓰면 이 합은 $$ \vert S \vert \cos(\psi + \alpha) $$이고, $$ \psi = -\alpha $$에서 최대입니다.

<br>

- $$ \psi_{0} = -\arg S = \arg \sum_{j} a_{j}\bar{b}_{j}, \qquad \mathbf{C}_{b}^{n}(t_{0}) = \mathbf{R}_{z}(\psi_{0}) \, \mathbf{C}_{\text{lvl}} \tag{35} $$

<br>

- 즉, GNSS가 본 가속도와 IMU가 본 가속도의 각도 차이를 평균한 것입니다. 곱에 크기가 들어 있으므로 가속도가 큰 구간이 자동으로 더 큰 비중을 갖습니다.
- 녹화 후 400초까지의 데이터에서 속력 2 m/s 이상, 가속도 0.4 m/s² 이상인 구간 53개를 사용했습니다. 기록이 끝난 뒤 한꺼번에 처리하므로 가능한 방법이고, 실시간이라면 그만큼 주행한 뒤에야 yaw를 알 수 있습니다.
- 이 추정치는 아주 정확하지 않아도 됩니다. EKF가 yaw 오차의 초기 표준편차를 5°로 두고 주행하면서 바로잡습니다.

<br>

## **8. Error-State EKF**

<br>

- 상태를 두 부분으로 나눕니다. 6장의 식으로 그대로 적분하는 `nominal state`와, 실제 값과의 차이인 `error state`입니다. 칼만 필터는 error state와 그 공분산만 다룹니다. 이 구조를 `ESKF(Error-State Kalman Filter)`라고 합니다.

<br>

- $$ \delta\mathbf{x} = \begin{bmatrix} \delta\mathbf{p}^{\top} & \delta\mathbf{v}^{\top} & \delta\boldsymbol{\theta}^{\top} & \delta\mathbf{b}_{g}^{\top} & \delta\mathbf{b}_{a}^{\top} \end{bmatrix}^{\top} \in \mathbb{R}^{15} \tag{36} $$

<br>

- $$ \begin{aligned} \mathbf{p} &= \hat{\mathbf{p}} + \delta\mathbf{p}, \qquad \mathbf{v} = \hat{\mathbf{v}} + \delta\mathbf{v}, \qquad \mathbf{C}_{b}^{n} = \mathrm{Exp}(\delta\boldsymbol{\theta}) \, \hat{\mathbf{C}} \\ \mathbf{b}_{g} &= \hat{\mathbf{b}}_{g} + \delta\mathbf{b}_{g}, \qquad \mathbf{b}_{a} = \hat{\mathbf{b}}_{a} + \delta\mathbf{b}_{a} \end{aligned} \tag{37} $$

<br>

- 이 방식의 이점은 두 가지입니다.
    - 오차는 항상 작으므로 1차 근사가 정확합니다. 비선형 적분은 nominal state가 맡습니다.
    - 회전 행렬은 원소가 9개지만 실제 자유도는 3입니다. 작은 rotation vector $$ \delta\boldsymbol{\theta} $$를 쓰면 제약 조건 없이 3개의 값으로 다룰 수 있습니다.
- 내비게이션이 안내하는 위치는 그대로 두고, 그 안내가 얼마나 틀렸는지만 따로 추적하는 방식이라고 생각하면 됩니다.

<br>

- $$ \delta\boldsymbol{\theta} $$는 navigation frame에서 본 작은 회전입니다. 로드리게스 공식에서 각도가 작으면 $$ \sin\theta \approx \theta $$이고 두 번째 항은 제곱이라 더 작으므로 버립니다.

<br>

- $$ \mathrm{Exp}(\delta\boldsymbol{\theta}) \approx \mathbf{I} + [\delta\boldsymbol{\theta}]_{\times} \tag{38} $$

<br>

- 이렇게 **작은 값끼리의 곱은 버린다**는 것이 이 장 전체의 규칙입니다. 식을 간단히 쓰기 위해 $$ \hat{\mathbf{f}} = \tilde{\mathbf{f}}^{b} - \hat{\mathbf{b}}_{a} $$, $$ \hat{\boldsymbol{\omega}} = \tilde{\boldsymbol{\omega}}^{b} - \hat{\mathbf{b}}_{g} $$라고 두겠습니다.

<br>

#### **속도 오차의 미분 방정식**

<br>

- 실제 속도와 nominal 속도의 변화율은 각각 다음과 같습니다. 실제 값 쪽에는 실제 자세와 bias를 "추정치 + 오차"로 바꿔 넣었습니다.

<br>

- $$ \begin{aligned} \dot{\mathbf{v}} &\approx (\mathbf{I} + [\delta\boldsymbol{\theta}]_{\times}) \, \hat{\mathbf{C}} \, (\hat{\mathbf{f}} - \delta\mathbf{b}_{a} - \mathbf{n}_{a}) + \mathbf{g}^{n} \\ \dot{\hat{\mathbf{v}}} &= \hat{\mathbf{C}}\hat{\mathbf{f}} + \mathbf{g}^{n} \end{aligned} \tag{39} $$

<br>

- 첫 줄의 괄호를 전개하고 작은 값끼리의 곱인 $$ [\delta\boldsymbol{\theta}]_{\times}\hat{\mathbf{C}}\delta\mathbf{b}_{a} $$와 $$ [\delta\boldsymbol{\theta}]_{\times}\hat{\mathbf{C}}\mathbf{n}_{a} $$를 버립니다.

<br>

- $$ \dot{\mathbf{v}} \approx \hat{\mathbf{C}}\hat{\mathbf{f}} - \hat{\mathbf{C}}\delta\mathbf{b}_{a} - \hat{\mathbf{C}}\mathbf{n}_{a} + [\delta\boldsymbol{\theta}]_{\times}\hat{\mathbf{C}}\hat{\mathbf{f}} + \mathbf{g}^{n} \tag{40} $$

<br>

- 두 변화율을 빼면 $$ \hat{\mathbf{C}}\hat{\mathbf{f}} $$와 $$ \mathbf{g}^{n} $$이 지워집니다. 마지막으로 외적의 순서를 바꾸는 $$ [\delta\boldsymbol{\theta}]_{\times}\mathbf{x} = -[\mathbf{x}]_{\times}\delta\boldsymbol{\theta} $$를 사용해 모든 항을 "행렬 × 오차" 모양으로 만듭니다.

<br>

- $$ \delta\dot{\mathbf{v}} = -[\hat{\mathbf{C}}\hat{\mathbf{f}}]_{\times} \, \delta\boldsymbol{\theta} - \hat{\mathbf{C}} \, \delta\mathbf{b}_{a} - \hat{\mathbf{C}} \, \mathbf{n}_{a} \tag{41} $$

<br>

- 세 항은 차례로 자세가 틀려서 specific force를 잘못 돌린 만큼, 남은 가속도 bias만큼, 가속도계의 떨림만큼 속도가 틀어진다는 뜻입니다.
- 정지 상태에서 $$ \hat{\mathbf{C}}\hat{\mathbf{f}} \approx [0, 0, g]^{\top} $$이므로 첫 항의 수평 크기는 $$ g \, \delta\theta $$입니다. 식 (25)에서 직관으로 구한 중력이 새는 오차가 그대로 나옵니다.

<br>

#### **자세 오차의 미분 방정식**

<br>

- 실제 자세는 식 (15)를 따르고, 실제 각속도는 $$ \hat{\boldsymbol{\omega}} - \delta\mathbf{b}_{g} - \mathbf{n}_{g} $$입니다.

<br>

- $$ \frac{d}{dt} \left( (\mathbf{I} + [\delta\boldsymbol{\theta}]_{\times}) \hat{\mathbf{C}} \right) = (\mathbf{I} + [\delta\boldsymbol{\theta}]_{\times}) \, \hat{\mathbf{C}} \, [\hat{\boldsymbol{\omega}} - \delta\mathbf{b}_{g} - \mathbf{n}_{g}]_{\times} \tag{42} $$

<br>

- 왼쪽은 곱의 미분으로 펼치고 $$ \dot{\hat{\mathbf{C}}} = \hat{\mathbf{C}}[\hat{\boldsymbol{\omega}}]_{\times} $$를 넣습니다. 오른쪽은 괄호를 풉니다.

<br>

- $$ \begin{aligned} \text{왼쪽} &= [\delta\dot{\boldsymbol{\theta}}]_{\times}\hat{\mathbf{C}} + (\mathbf{I} + [\delta\boldsymbol{\theta}]_{\times}) \, \hat{\mathbf{C}} \, [\hat{\boldsymbol{\omega}}]_{\times} \\ \text{오른쪽} &= (\mathbf{I} + [\delta\boldsymbol{\theta}]_{\times}) \, \hat{\mathbf{C}} \, [\hat{\boldsymbol{\omega}}]_{\times} - (\mathbf{I} + [\delta\boldsymbol{\theta}]_{\times}) \, \hat{\mathbf{C}} \, [\delta\mathbf{b}_{g} + \mathbf{n}_{g}]_{\times} \end{aligned} \tag{43} $$

<br>

- 양쪽의 같은 항을 지우고 작은 값끼리의 곱을 버립니다. 그다음 오른쪽에 $$ \hat{\mathbf{C}}^{\top} $$를 곱합니다.

<br>

- $$ [\delta\dot{\boldsymbol{\theta}}]_{\times} = -\hat{\mathbf{C}} \, [\delta\mathbf{b}_{g} + \mathbf{n}_{g}]_{\times} \, \hat{\mathbf{C}}^{\top} \tag{44} $$

<br>

- 여기서 $$ \mathbf{C}[\mathbf{a}]_{\times}\mathbf{C}^{\top} = [\mathbf{C}\mathbf{a}]_{\times} $$라는 성질을 사용합니다. 임의의 $$ \mathbf{x} $$를 곱하면 확인할 수 있습니다.

<br>

- $$ \mathbf{C}[\mathbf{a}]_{\times}\mathbf{C}^{\top}\mathbf{x} = \mathbf{C}(\mathbf{a} \times \mathbf{C}^{\top}\mathbf{x}) = (\mathbf{C}\mathbf{a}) \times \mathbf{x} = [\mathbf{C}\mathbf{a}]_{\times}\mathbf{x} \tag{45} $$

<br>

- 양쪽이 모두 skew-symmetric matrix이므로 안의 벡터도 같습니다.

<br>

- $$ \delta\dot{\boldsymbol{\theta}} = -\hat{\mathbf{C}} \, \delta\mathbf{b}_{g} - \hat{\mathbf{C}} \, \mathbf{n}_{g} \tag{46} $$

<br>

- 즉, 자세 오차는 아직 빼지 못한 자이로 bias가 매 순간 더해져서 커집니다.

<br>

#### **오차 전파와 예측**

<br>

- 위치 오차는 $$ \delta\dot{\mathbf{p}} = \delta\mathbf{v} $$이고, bias 오차는 random walk이므로 노이즈로만 변합니다. 다섯 개의 식을 모으면 선형 시스템이 됩니다.

<br>

- $$ \delta\dot{\mathbf{x}} = \underbrace{\begin{bmatrix} \mathbf{0} & \mathbf{I} & \mathbf{0} & \mathbf{0} & \mathbf{0} \\ \mathbf{0} & \mathbf{0} & -[\hat{\mathbf{C}}\hat{\mathbf{f}}]_{\times} & \mathbf{0} & -\hat{\mathbf{C}} \\ \mathbf{0} & \mathbf{0} & \mathbf{0} & -\hat{\mathbf{C}} & \mathbf{0} \\ \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} \\ \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} \end{bmatrix}}_{\mathbf{F}_{c}} \begin{bmatrix} \delta\mathbf{p} \\ \delta\mathbf{v} \\ \delta\boldsymbol{\theta} \\ \delta\mathbf{b}_{g} \\ \delta\mathbf{b}_{a} \end{bmatrix} + \begin{bmatrix} \mathbf{0} \\ -\hat{\mathbf{C}}\mathbf{n}_{a} \\ -\hat{\mathbf{C}}\mathbf{n}_{g} \\ \mathbf{n}_{bg} \\ \mathbf{n}_{ba} \end{bmatrix} \tag{47} $$

<br>

- 이 행렬에서 오차가 흐르는 길이 보입니다. **자이로 bias → 자세 → 속도 → 위치** 순서이며, 식 (26)의 세제곱 오차가 바로 이 세 단계입니다.
- 거꾸로 GNSS가 위치를 알려 주면 같은 길을 거슬러 자세와 bias까지 고칠 수 있습니다.

<br>

- $$ \Delta t $$가 0.01초로 짧으므로 한 스텝의 변화는 "변화율 × 시간"으로 근사합니다.

<br>

- $$ \delta\mathbf{x}_{k+1} \approx \delta\mathbf{x}_{k} + \mathbf{F}_{c} \, \delta\mathbf{x}_{k} \, \Delta t = \mathbf{F}_{k} \, \delta\mathbf{x}_{k}, \qquad \mathbf{F}_{k} = \mathbf{I} + \mathbf{F}_{c}\Delta t \tag{48} $$

<br>

- White noise를 $$ \Delta t $$ 동안 적분하면 서로 독립인 조각이 더해지므로 분산이 시간에 비례합니다. 세 축의 노이즈 크기가 같다고 보면 회전해도 공분산은 그대로입니다.

<br>

- $$ \mathrm{Var}\left[ \int_{0}^{\Delta t} n(t) \, dt \right] = \sigma^{2}\Delta t, \qquad \hat{\mathbf{C}}(\sigma^{2}\mathbf{I})\hat{\mathbf{C}}^{\top} = \sigma^{2}\mathbf{I} \tag{49} $$

<br>

- $$ \mathbf{Q}_{k} = \mathrm{diag}\left( \mathbf{0}, \; \sigma_{a}^{2}\Delta t \, \mathbf{I}, \; \sigma_{g}^{2}\Delta t \, \mathbf{I}, \; \sigma_{bg}^{2}\Delta t \, \mathbf{I}, \; \sigma_{ba}^{2}\Delta t \, \mathbf{I} \right) \tag{50} $$

<br>

- 이전 오차와 새 노이즈는 서로 독립이므로 교차항의 기댓값은 0입니다. 따라서 공분산은 칼만 필터의 예측 식과 같은 모양으로 전파됩니다.

<br>

- $$ \begin{aligned} \mathbf{P}_{k} &= \mathrm{E}\left[ (\mathbf{F}_{k}\delta\mathbf{x}'_{k-1} + \mathbf{w}_{k})(\mathbf{F}_{k}\delta\mathbf{x}'_{k-1} + \mathbf{w}_{k})^{\top} \right] \\ &= \mathbf{F}_{k} \, \mathbf{P}'_{k-1} \, \mathbf{F}_{k}^{\top} + \mathbf{Q}_{k} \end{aligned} \tag{51} $$

<br>

#### **Update와 injection**

<br>

- 측정은 $$ \mathbf{z}_{k} = h(\mathbf{x}_{k}) + \mathbf{v}_{k} $$이고 $$ \mathbf{v}_{k} $$의 공분산은 $$ \mathbf{R}_{k} $$입니다. 실제 상태를 "nominal state + 오차"로 두고 1차까지 전개하면, 측정과 예측의 차이인 `innovation`은 오차에 대한 선형 측정이 됩니다.

<br>

- $$ \mathbf{z}_{k} - h(\hat{\mathbf{x}}_{k}) \approx \mathbf{H}_{k} \, \delta\mathbf{x}_{k} + \mathbf{v}_{k} \tag{52} $$

<br>

- 추정치를 $$ \delta\hat{\mathbf{x}}'_{k} = \mathbf{K}_{k}(\mathbf{z}_{k} - h(\hat{\mathbf{x}}_{k})) $$로 두면 남는 오차와 그 공분산은 다음과 같습니다. 아래 식을 `Joseph form`이라고 합니다.

<br>

- $$ \begin{aligned} \delta\mathbf{x}_{k} - \delta\hat{\mathbf{x}}'_{k} &= (\mathbf{I} - \mathbf{K}_{k}\mathbf{H}_{k}) \, \delta\mathbf{x}_{k} - \mathbf{K}_{k}\mathbf{v}_{k} \\ \mathbf{P}'_{k} &= (\mathbf{I} - \mathbf{K}_{k}\mathbf{H}_{k}) \, \mathbf{P}_{k} \, (\mathbf{I} - \mathbf{K}_{k}\mathbf{H}_{k})^{\top} + \mathbf{K}_{k}\mathbf{R}_{k}\mathbf{K}_{k}^{\top} \end{aligned} \tag{53} $$

<br>

- Kalman gain은 남은 오차의 분산 합 $$ \mathrm{tr}(\mathbf{P}') $$를 가장 작게 만드는 $$ \mathbf{K} $$입니다. 식 (53)을 전개하고 $$ \mathbf{K} $$로 미분해 0으로 둡니다. 아래 첨자 $$ k $$는 생략했습니다.

<br>

- $$ \begin{aligned} \mathrm{tr}(\mathbf{P}') &= \mathrm{tr}(\mathbf{P}) - 2 \, \mathrm{tr}(\mathbf{K}\mathbf{H}\mathbf{P}) + \mathrm{tr}\left( \mathbf{K}(\mathbf{H}\mathbf{P}\mathbf{H}^{\top} + \mathbf{R})\mathbf{K}^{\top} \right) \\ \frac{\partial \, \mathrm{tr}(\mathbf{P}')}{\partial \mathbf{K}} &= -2 \, \mathbf{P}\mathbf{H}^{\top} + 2 \, \mathbf{K}(\mathbf{H}\mathbf{P}\mathbf{H}^{\top} + \mathbf{R}) = \mathbf{0} \end{aligned} \tag{54} $$

<br>

- $$ \mathbf{K}_{k} = \mathbf{P}_{k}\mathbf{H}_{k}^{\top} \left( \mathbf{H}_{k}\mathbf{P}_{k}\mathbf{H}_{k}^{\top} + \mathbf{R}_{k} \right)^{-1} \tag{55} $$

<br>

- `Kalman gain`은 예측과 측정 중 무엇을 얼마나 믿을지 정하는 비율입니다. 예측의 불확실성이 크고 측정의 불확실성이 작으면 측정 쪽으로 많이 당깁니다.
- Optimal gain에서는 Joseph form과 $$ (\mathbf{I} - \mathbf{K}\mathbf{H})\mathbf{P} $$가 같습니다. 그래도 Joseph form을 쓰는 이유는 반올림 오차가 쌓여도 공분산의 symmetric, positive semi-definite 성질이 잘 유지되기 때문입니다.

<br>

- 추정한 오차는 nominal state에 더해 넣고(`injection`) 오차는 다시 0으로 돌립니다. 자세만 더하는 대신 왼쪽에 회전을 곱합니다.

<br>

- $$ \begin{aligned} \hat{\mathbf{p}}' &= \hat{\mathbf{p}} + \delta\hat{\mathbf{p}}', \qquad \hat{\mathbf{v}}' = \hat{\mathbf{v}} + \delta\hat{\mathbf{v}}', \qquad \hat{\mathbf{C}}' = \mathrm{Exp}(\delta\hat{\boldsymbol{\theta}}') \, \hat{\mathbf{C}} \\ \hat{\mathbf{b}}'_{g} &= \hat{\mathbf{b}}_{g} + \delta\hat{\mathbf{b}}'_{g}, \qquad \hat{\mathbf{b}}'_{a} = \hat{\mathbf{b}}_{a} + \delta\hat{\mathbf{b}}'_{a} \end{aligned} \tag{56} $$

<br>

- 위치만 측정해도 bias가 고쳐지는 이유는 $$ \mathbf{F}_{k} $$의 off-diagonal block 때문입니다. 예측을 거듭하면 $$ \mathbf{P}_{k} $$에 "bias가 이만큼 틀리면 위치가 이렇게 틀어진다"는 상관관계가 쌓이고, Kalman gain이 이 관계를 따라 bias까지 고칩니다.
- 이 글에서 사용한 값은 다음과 같습니다. 정지 상태의 노이즈를 참고해 손으로 정했으며, $$ \sigma_{a} $$는 주행 중 진동까지 생각해 크게 잡았습니다.

<br>

| 파라미터 | 값 | 의미 |
|---|---|---|
| $$ \sigma_{a} $$ | 0.08 m/s/√s | 가속도 노이즈 |
| $$ \sigma_{g} $$ | 6×10⁻⁴ rad/√s | 자이로 노이즈 |
| $$ \sigma_{bg} $$ | 2×10⁻⁵ rad/s/√s | 자이로 bias random walk |
| $$ \sigma_{ba} $$ | 2×10⁻³ m/s²/√s | 가속도 bias random walk |
| 초기 위치 | 수평 2 m, 수직 3 m | 초기 표준편차 |
| 초기 속도 | 0.1 m/s | 초기 표준편차 |
| 초기 자세 | roll, pitch 1°, yaw 5° | 초기 표준편차 |
| 초기 bias | 자이로 0.05°/s, 가속도 0.1 m/s² | 초기 표준편차 |

<br>

## **9. Measurement Update**

<br>

- Update에 사용하는 정보는 세 가지입니다. ZUPT와 NHC는 센서가 잰 값이 아니라 이미 알고 있는 사실을 측정처럼 넣는 `pseudo-measurement`입니다. 그래서 터널 안에서도 계속 쓸 수 있습니다.

<br>

| 측정 | 내용 | 표준편차 | 주기 |
|---|---|---|---|
| GNSS 위치 | 동, 북, 위 위치 | 수평 max(1.5 m, 수평 정확도의 절반), 수직 max(2 m, 수직 정확도) | 1 Hz |
| GNSS 속도 | 동, 북 속도 | 식 (59) | 1 Hz, 2 m/s 이상 |
| ZUPT | 속도 = 0 | 0.02 m/s | 정차 중 10 Hz |
| NHC | 차의 옆, 위 방향 속도 = 0 | 0.1 m/s | 주행 중 10 Hz |

<br>

#### **GNSS 위치와 속도**

<br>

- 위치 측정은 상태의 위치를 직접 보므로 $$ \mathbf{H}_{k} $$는 $$ \delta\mathbf{p} $$ 자리만 단위 행렬입니다.

<br>

- $$ \mathbf{z}_{k} = \begin{bmatrix} p_{E} & p_{N} & p_{U} \end{bmatrix}^{\top}, \qquad \mathbf{H}_{k} = \begin{bmatrix} \mathbf{I} & \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} \end{bmatrix} \tag{57} $$

<br>

- 속도는 GNSS의 속력 $$ s $$와 bearing $$ \beta $$로 만듭니다. Bearing은 북쪽에서 시계 방향으로 재므로 북쪽 성분이 $$ \cos $$, 동쪽 성분이 $$ \sin $$입니다. $$ \mathbf{E}_{xy} $$는 x, y 행만 골라내는 행렬입니다.

<br>

- $$ \mathbf{z}_{k} = \begin{bmatrix} s \sin\beta \\ s \cos\beta \end{bmatrix}, \qquad \mathbf{H}_{k} = \begin{bmatrix} \mathbf{0} & \mathbf{E}_{xy} & \mathbf{0} & \mathbf{0} & \mathbf{0} \end{bmatrix} \tag{58} $$

<br>

- 속력 오차 $$ \sigma_{s} $$는 진행 방향으로 속도를 틀리게 합니다. Bearing이 $$ \delta\beta $$ 틀리면 화살표 끝이 옆으로 $$ s \, \delta\beta $$만큼 밀립니다. 두 방향이 수직이므로 분산을 더한 값은 어느 축에서 보아도 실제보다 작지 않은 보수적인 값입니다.

<br>

- $$ \sigma_{v}^{2} = \sigma_{s}^{2} + (s \, \sigma_{\beta})^{2} \tag{59} $$

<br>

- 폰이 알려 준 속력 정확도와 bearing 정확도를 각각 $$ \sigma_{s} $$, $$ \sigma_{\beta} $$로 사용하되, 지나치게 작은 값을 막기 위해 최소 0.2 m/s와 1°로 제한했습니다. Bearing 정확도가 20°보다 나쁘면 사용하지 않습니다.
- 위치의 표준편차로 수평 정확도의 절반을 사용한 이유는, 이 폰이 주행 대부분에서 수평 정확도를 약 9.94 m로 고정해서 내보냈지만 궤적은 그보다 훨씬 매끄러웠기 때문입니다.
- 이 설정이 지나친지는 `NIS(Normalized Innovation Squared)`로 확인할 수 있습니다. Innovation을 예상한 공분산으로 normalize한 값으로, 3차원 위치라면 평균이 3이어야 합니다. 실제 평균은 0.40으로 훨씬 작았습니다. 절반으로 줄여도 여전히 GNSS 오차를 실제보다 크게 잡고 있다는 뜻입니다.

<br>

#### **ZUPT: 정차 중 속도는 0**

<br>

- 차가 멈추면 속도는 0입니다. 이것을 측정으로 넣는 방법이 `ZUPT(Zero-velocity UPdaTe)`입니다.

<br>

- $$ \mathbf{z}_{k} = \mathbf{0}, \qquad h(\hat{\mathbf{x}}_{k}) = \hat{\mathbf{v}}_{k}, \qquad \mathbf{H}_{k} = \begin{bmatrix} \mathbf{0} & \mathbf{I} & \mathbf{0} & \mathbf{0} & \mathbf{0} \end{bmatrix} \tag{60} $$

<br>

- 정차는 **IMU만으로** 판정했습니다. 0.5초 window에서 가속도 크기의 표준편차와 자이로 크기의 평균을 구하고, 두 값이 모두 출발 전 정차 구간에서 본 중앙값의 5배보다 작으면 정차로 봅니다. 기준값은 각각 0.044 m/s²와 0.31°/s입니다.
- GNSS 속력과 비교하면 5초 이상 멈춘 구간의 98%를 찾았고, 1 m/s보다 빠르게 달릴 때 정차로 잘못 판정한 적은 없었습니다.
- 정차 중에는 수평 가속도도 0이어야 하므로 $$ \mathbf{P}_{k} $$의 상관관계를 통해 기울기와 가속도 bias, 그리고 그동안 쌓인 위치 오차의 일부까지 함께 바로잡힙니다.

<br>

#### **NHC: 차는 옆으로 미끄러지지 않는다**

<br>

- 땅 위를 구르는 차는 차체 옆이나 위로 거의 움직이지 않습니다. 이 조건을 `NHC(Non-Holonomic Constraint)`라고 합니다. 폰에서 차량으로의 회전, 즉 mounting angle $$ \mathbf{C}_{b}^{v} $$를 알면 다음 measurement model이 됩니다.

<br>

- $$ h(\mathbf{x}) = \mathbf{E}_{yz} \, \mathbf{C}_{b}^{v} \, (\mathbf{C}_{b}^{n})^{\top}\mathbf{v}^{n}, \qquad \mathbf{z}_{k} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}, \qquad \mathbf{E}_{yz} = \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix} \tag{61} $$

<br>

- 땅 기준 속도를 폰 기준으로, 다시 차량 기준으로 바꾼 뒤 옆(y)과 위(z) 성분만 골라내는 식입니다.
- 속도와 자세가 곱해져 있어 비선형이므로 $$ \mathbf{H}_{k} $$를 유도해야 합니다. 폰 기준 속도 $$ \mathbf{v}^{b} $$에 식 (37)을 넣습니다. 회전의 전치는 반대 회전이므로 $$ \mathrm{Exp}(\delta\boldsymbol{\theta})^{\top} \approx \mathbf{I} - [\delta\boldsymbol{\theta}]_{\times} $$입니다.

<br>

- $$ \begin{aligned} \mathbf{v}^{b} &= \hat{\mathbf{C}}^{\top} (\mathbf{I} - [\delta\boldsymbol{\theta}]_{\times})(\hat{\mathbf{v}} + \delta\mathbf{v}) \\ &\approx \hat{\mathbf{C}}^{\top}\hat{\mathbf{v}} + \hat{\mathbf{C}}^{\top}\delta\mathbf{v} - \hat{\mathbf{C}}^{\top}[\delta\boldsymbol{\theta}]_{\times}\hat{\mathbf{v}} \\ &= \hat{\mathbf{C}}^{\top}\hat{\mathbf{v}} + \hat{\mathbf{C}}^{\top}\delta\mathbf{v} + \hat{\mathbf{C}}^{\top}[\hat{\mathbf{v}}]_{\times}\delta\boldsymbol{\theta} \end{aligned} \tag{62} $$

<br>

- 두 번째 줄에서 작은 값끼리의 곱을 버렸고, 세 번째 줄에서 외적의 순서를 바꿨습니다. $$ \delta\mathbf{v} $$와 $$ \delta\boldsymbol{\theta} $$ 앞의 행렬을 모으면 $$ \mathbf{H}_{k} $$가 됩니다.

<br>

- $$ \mathbf{H}_{k} = \mathbf{E}_{yz} \, \mathbf{C}_{b}^{v} \begin{bmatrix} \mathbf{0} & \hat{\mathbf{C}}^{\top} & \hat{\mathbf{C}}^{\top}[\hat{\mathbf{v}}]_{\times} & \mathbf{0} & \mathbf{0} \end{bmatrix} \tag{63} $$

<br>

- $$ \delta\boldsymbol{\theta} $$ 항이 있으므로 NHC는 속도뿐 아니라 자세에도 영향을 줍니다. 다만 주의할 점이 있습니다. **NHC는 차체의 방향과 속도의 방향을 서로 맞출 뿐, 북쪽이 어디인지는 알려 주지 않습니다.** 두 방향이 함께 틀어지면 NHC는 알아차릴 수 없습니다. 이 한계는 11장에서 숫자로 확인하겠습니다.

<br>

- Mounting angle은 필터를 두 번 돌려 구했습니다. 먼저 NHC 없이 돌린 뒤, 속력 5 m/s 이상인 구간에서 body frame으로 본 속도 방향의 평균을 차량 전방축 $$ \mathbf{x}_{v} $$로 합니다. $$ \langle \cdot \rangle $$는 이 구간의 평균입니다.
- 위쪽축 $$ \mathbf{z}_{v} $$는 폰에서 본 위쪽 방향에서 전방 성분을 빼서 전방축에 수직으로 만듭니다.

<br>

- $$ \begin{aligned} \mathbf{x}_{v} &= \mathrm{normalize}\left\langle \frac{\hat{\mathbf{C}}^{\top}\hat{\mathbf{v}}}{\Vert \hat{\mathbf{v}} \Vert} \right\rangle, \qquad \mathbf{u} = \left\langle \hat{\mathbf{C}}^{\top}\mathbf{e}_{z} \right\rangle \\ \mathbf{z}_{v} &= \mathrm{normalize}\left( \mathbf{u} - (\mathbf{u}^{\top}\mathbf{x}_{v}) \, \mathbf{x}_{v} \right), \qquad \mathbf{y}_{v} = \mathbf{z}_{v} \times \mathbf{x}_{v} \\ \mathbf{C}_{b}^{v} &= \begin{bmatrix} \mathbf{x}_{v} & \mathbf{y}_{v} & \mathbf{z}_{v} \end{bmatrix}^{\top} \end{aligned} \tag{64} $$

<br>

- 전방축은 body frame에서 (-0.020, 0.992, -0.122)였습니다. 폰의 화면 위쪽(y축)이 거의 차의 앞을 향하고 약 7° 기울어 있다는 뜻입니다. 7장에서 중력으로 구한 기울기 7.0°와 일치합니다.

<br>

## **10. 전체 흐름과 코드**

<br>
<center><img src="../assets/img/autodrive/ose/gnss_ins_smartphone/2.png" alt="GNSS/INS 결합 필터의 예측과 update 흐름도" style="width: 700px;"/></center>
<br>

- IMU가 들어오는 0.01초마다 ① ~ ③의 예측을 하고, 측정이 있는 스텝에서만 ④ ~ ⑤의 update를 합니다. GNSS는 100 스텝에 한 번, ZUPT와 NHC는 10 스텝에 한 번입니다.
- Nominal state는 비선형 식을 그대로 사용하고, 공분산만 선형화한 $$ \mathbf{F}_{k} $$와 $$ \mathbf{H}_{k} $$를 사용합니다.

<br>

- 지금까지 유도한 식을 코드로 옮기면 다음과 같습니다. 주석의 번호는 본문의 식 번호입니다.

<br>

```python
import numpy as np

g_n = np.array([0, 0, -9.80665])

def skew(a):                                                      # (9)
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])

def Exp(phi):                                                     # (20)
    th = np.linalg.norm(phi)
    if th < 1e-12:
        return np.eye(3) + skew(phi)
    K = skew(phi / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K

class ESKF:
    # error state 순서 : dp(0:3) dv(3:6) dtheta(6:9) dbg(9:12) dba(12:15)
    def __init__(self, p, v, C, bg, ba, P, sig_a, sig_g, sig_bg, sig_ba):
        self.p, self.v, self.C, self.bg, self.ba, self.P = p, v, C, bg, ba, P
        self.q = np.r_[np.zeros(3), np.repeat([sig_a, sig_g, sig_bg, sig_ba], 3)] ** 2

    def predict(self, w_meas, f_meas, dt):
        fn = self.C @ (f_meas - self.ba)
        a = fn + g_n                                              # (21)
        F = np.eye(15)                                            # (47), (48)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -skew(fn) * dt
        F[3:6, 12:15] = -self.C * dt
        F[6:9, 9:12] = -self.C * dt
        self.p = self.p + self.v * dt + 0.5 * a * dt ** 2         # (23)
        self.v = self.v + a * dt
        self.C = self.C @ Exp((w_meas - self.bg) * dt)
        self.P = F @ self.P @ F.T + np.diag(self.q * dt)          # (50), (51)

    def update(self, r, H, R):                                    # r = z - h(x)
        K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + R)    # (55)
        dx = K @ r
        A = np.eye(15) - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T                   # (53)
        self.p = self.p + dx[0:3]                                 # (56)
        self.v = self.v + dx[3:6]
        self.C = Exp(dx[6:9]) @ self.C
        self.bg = self.bg + dx[9:12]
        self.ba = self.ba + dx[12:15]

    def gnss_position(self, z, sigma):                            # (57)
        H = np.zeros((3, 15)); H[:, 0:3] = np.eye(3)
        self.update(z - self.p, H, np.diag(np.square(sigma)))

    def gnss_velocity(self, s, beta, sigma):                      # (58)
        H = np.zeros((2, 15)); H[0, 3] = H[1, 4] = 1
        z = np.array([s * np.sin(beta), s * np.cos(beta)])
        self.update(z - self.v[:2], H, np.eye(2) * sigma ** 2)

    def zupt(self, sigma=0.02):                                   # (60)
        H = np.zeros((3, 15)); H[:, 3:6] = np.eye(3)
        self.update(-self.v, H, np.eye(3) * sigma ** 2)

    def nhc(self, C_bv, sigma=0.1):                               # (61), (63)
        H = np.zeros((3, 15))
        H[:, 3:6] = self.C.T
        H[:, 6:9] = self.C.T @ skew(self.v)
        r = -(C_bv @ self.C.T @ self.v)[1:3]
        self.update(r, (C_bv @ H)[1:3], np.eye(2) * sigma ** 2)
```

<br>

## **11. 결과 비교**

<br>

- 비교 기준은 폰의 GNSS 측위입니다. **Ground truth가 아닙니다.** Ground truth를 얻으려면 cm급 RTK GNSS 같은 장비가 필요하지만 이 실험에는 없었습니다. 따라서 수 m 이하의 차이는 의미를 두지 않고 수십 m 이상의 차이만 판단에 사용하겠습니다.
- 주행 데이터는 끝 10초를 자른 것 외에는 손대지 않았습니다.

<br>

#### **전체 주행**

<br>
<center><img src="../assets/img/autodrive/ose/gnss_ins_smartphone/3.png" alt="19분 주행의 GNSS만, IMU만, GNSS + IMU 궤적" style="width: 700px;"/></center>
<br>

- 네모는 출발점, 세모는 도착점입니다. 여기서 `IMU만`은 GNSS + IMU와 똑같은 필터에서 GNSS update만 모두 뺀 것입니다. ZUPT와 NHC는 그대로 사용합니다.
- 아래 지도에서 세 방식을 켜고 끄거나 시각을 옮기며 직접 비교해 볼 수 있습니다. `터널` 버튼을 누르면 GNSS가 끊긴 구간으로 이동합니다.

<br>
<center><iframe src="../assets/img/autodrive/ose/gnss_ins_smartphone/track_map.html" title="위성지도 위에서 GNSS만, IMU만, GNSS + IMU 궤적 비교" width="100%" height="680" style="border:0" loading="lazy"></iframe></center>
<br>

<br>

| 방식 | 결과 |
|---|---|
| GNSS만 | 터널 29초와 그 뒤 10초 구간이 비어 있음 |
| IMU만 (ZUPT + NHC) | 도착할 때 995 m 벗어남 |
| GNSS + IMU | 끊김 없음, GNSS와의 차이 중앙값 1.0 m, 95%가 3.2 m 이하 |

<br>

- GNSS + IMU는 GNSS가 있는 동안 GNSS를 거의 그대로 따라갑니다. 따라서 이 데이터만으로는 결합한 위치가 GNSS보다 정확해졌다고 말할 수 없습니다. 차이는 GNSS가 없는 구간에서 드러납니다.
- IMU만은 전체 모양은 비슷하지만 궤적이 점점 돌아갑니다. 다만 이 결과도 GNSS의 도움을 받은 것입니다. 출발 위치, 7장의 초기 yaw, 9장의 mounting angle은 GNSS로 구한 값을 미리 주었기 때문입니다.

<br>

#### **IMU만으로 얼마나 버틸까?**

<br>

- IMU만 방식에 pseudo-measurement를 하나씩 더해 가며 폰 GNSS와의 수평 거리를 비교했습니다.

<br>

| 출발 후 | 순수 적분 | + ZUPT | + ZUPT + NHC |
|---|---|---|---|
| 1분 | 124 m | 17 m | 34 m |
| 2분 | 775 m | 14 m | 82 m |
| 5분 | 9.2 km | 20 m | 178 m |
| 10분 | 65.6 km | 1.2 km | 698 m |
| 도착 (18분 20초) | 314 km | 153 m | 995 m |

<br>
<center><img src="../assets/img/autodrive/ose/gnss_ins_smartphone/4.png" alt="IMU만 적분한 위치 오차가 시간에 따라 커지는 모습" style="width: 800px;"/></center>
<br>

- 세로축은 한 칸에 10배인 로그 눈금이고, 회색 띠는 정차 구간입니다. 0.3 m보다 작은 값은 0.3 m에 그렸습니다.
- **순수 적분**은 6장의 계산대로 시간의 거듭제곱으로 커져 18분 뒤 314 km가 되었습니다.
- **ZUPT**는 정차할 때마다 오차를 끌어내립니다. 다만 주행이 길어지면 그 사이에 크게 벌어져 10분 무렵 1.2 km까지 커졌습니다.
- **NHC**를 더하면 10분 무렵의 급격한 증가는 줄었지만, 표의 나머지 시점에서는 오히려 ZUPT만 쓴 쪽보다 나빴습니다.

<br>

- 두 결과의 차이는 heading에서 가장 크게 나타났습니다. 도착할 때 NHC를 쓴 쪽의 heading은 GNSS + IMU와 72° 차이가 났고, ZUPT만 쓴 쪽은 15° 차이였습니다. 9장에서 본 것처럼 NHC는 북쪽을 알려 주지 않으므로, 속도가 틀어지면 heading까지 그쪽으로 끌고 갑니다.
- 필터는 이 오차를 알지 못합니다. 필터가 계산한 heading의 표준편차는 약 1°였습니다. 0.1초마다 들어오는 NHC를 매번 독립인 새 정보로 다루어 overconfident하게 된 것으로 보입니다.
- 실제로 NHC의 표준편차를 0.1 m/s에서 0.5 m/s로 느슨하게 바꾸면 도착 오차는 995 m에서 333 m로, heading 차이는 72°에서 25°로 줄었습니다. 즉, **IMU만 사용한 수치는 설정에 따라 크게 달라지므로** 크기의 감을 잡는 용도로만 보는 것이 좋습니다.
- 회전할 때 폰 위치에서 생기는 옆 방향 속도도 영향을 줄 수 있습니다. NHC는 뒷바퀴 축에서 성립하는데 폰은 그보다 앞에 있기 때문입니다. 다만 1 Hz GNSS로는 그 거리를 의미 있게 추정할 수 없어 이 글의 모델에는 넣지 않았습니다.

<br>

#### **터널: GNSS가 끊긴 29초**

<br>

- 위례대로의 터널에서 마지막 측위부터 출구의 첫 측위까지 29초, 약 390 m 동안 GNSS가 없었습니다.

<br>
<center><img src="../assets/img/autodrive/ose/gnss_ins_smartphone/5.jpg" alt="위성사진 위의 터널 구간. 주황은 GNSS만, 분홍은 IMU만" style="width: 900px;"/></center>
<center>위성사진 출처 : Esri World Imagery</center>
<br>

- 주황색은 GNSS만, 분홍색은 터널 직전 상태에서 IMU만 적분한 결과입니다. 주황색 점 두 개 사이가 실제로 GNSS가 끊긴 구간입니다. IMU만은 도로를 벗어나 숲 쪽으로 밀렸습니다.

<br>

- 무엇이 오차를 줄였는지 알아보기 위해 **bias**와 **NHC**를 하나씩 바꿔 네 가지로 비교했습니다. 네 방식 모두 터널 직전 결합 필터의 위치, 속도, 자세에서 출발합니다.

<br>
<center><img src="../assets/img/autodrive/ose/gnss_ins_smartphone/6.png" alt="터널 구간에서 네 가지 방식의 궤적과 출구 오차" style="width: 700px;"/></center>
<br>

| 출구 첫 GNSS와의 거리 | NHC 없음 | NHC 있음 |
|---|---|---|
| 출발 전 정차 평균 bias | 35.0 m (IMU만) | 2.1 m |
| 터널 직전까지 배운 bias | 20.6 m | 4.0 m (GNSS + IMU) |

<br>

- **NHC의 효과가 가장 컸습니다.** 어느 bias를 쓰든 출구 오차가 수 m로 줄었습니다. 짧은 시간에는 직전까지 맞춰 둔 heading이 아직 정확하므로, 앞에서 본 NHC의 약점이 드러나지 않습니다.
- **Bias를 배운 효과**는 NHC가 없을 때 35.0 m에서 20.6 m로 나타났습니다. NHC가 있으면 2.1 m와 4.0 m로 갈렸지만, 출구 첫 측위의 수평 정확도가 3.8 m(그림의 원)이므로 어느 쪽이 낫다고 말할 수 없습니다.
- 35.0 m는 6장의 식으로 설명됩니다. 필터가 터널 직전까지 추정한 폰 x축 가속도 bias는 0.076 m/s²이고, 폰의 x축은 거의 차의 오른쪽입니다. 식 (24)에 29초를 넣으면 약 32 m이고, 실제로 차의 오른쪽으로 35 m 밀렸습니다.
- 출구 직전에 필터가 스스로 계산한 수평 위치의 표준편차는 약 16 m였습니다. 실제 오차 4.0 m보다 크므로 이 구간에서 필터는 보수적이었습니다.
- 터널 1곳에서 얻은 결과이므로 다른 도로에서도 같은 크기로 나온다고 볼 수는 없습니다.

<br>

#### **필터가 배운 bias**

<br>
<center><img src="../assets/img/autodrive/ose/gnss_ins_smartphone/7.png" alt="필터가 추정한 자이로 bias의 변화" style="width: 800px;"/></center>
<br>

- 자이로 bias 추정값이 출발 전 정차 평균에서 얼마나 달라졌는지 나타낸 그래프입니다. 띠는 필터가 계산한 표준편차(1σ)이고, 회색 세로 띠는 터널입니다.
- 주행이 끝날 때 y축은 0.029°/s, z축은 0.022°/s 달라졌습니다. 1.538°/s인 y축 bias 자체와 비교하면 작은 변화입니다. 이 주행에서는 **출발 전 1분 정차만으로도 자이로 bias의 대부분을 구할 수 있었습니다.**

<br>

#### **Heading: 정차와 저속**

<br>
<center><img src="../assets/img/autodrive/ose/gnss_ins_smartphone/8.png" alt="86초 정차 전후의 GNSS bearing과 GNSS + IMU heading" style="width: 800px;"/></center>
<br>

- GNSS bearing은 차가 움직여야만 의미가 있습니다. 이 폰은 정차 중 bearing을 0°로 내보냈고, 멈추기 직전과 출발 직후에는 -9°까지 튀었습니다.
- GNSS + IMU의 heading은 86초 정차하는 동안 19.1° ~ 19.2°로 유지되었습니다.
- 다만 출발 직후 약 10초 동안에는 11°까지 내려갔다가 돌아왔습니다. 속력이 막 2 m/s를 넘은 순간의 GNSS bearing이 아직 틀렸는데도 폰은 정확도를 약 2°로 알려 주어, 필터가 그 값을 믿었기 때문입니다. 속도 update를 시작하는 속력을 더 높이면 줄일 수 있습니다.
- 속력 5 m/s 이상에서는 결합 heading과 GNSS bearing의 차이가 중앙값 0.4°, 95%가 1.5° 이하였습니다.

<br>

## **12. 정리와 한계**

<br>

- 스마트폰 한 대로 GNSS/INS 결합의 전체 과정을 살펴보았습니다. 결과를 요약하면 다음과 같습니다.
    - IMU 적분의 오차는 시간의 제곱과 세제곱으로 커집니다. 순수 적분은 5분 만에 9.2 km, pseudo-measurement를 모두 더해도 도착할 때 995 m 벗어났습니다.
    - GNSS가 있는 동안 GNSS + IMU의 위치는 GNSS와 거의 같습니다. 대신 끊김이 없고 정차 중에도 heading이 유지됩니다.
    - 29초 터널에서 출구 오차는 IMU만 35.0 m, GNSS + IMU 4.0 m였습니다. 대부분은 NHC의 효과였습니다.
    - NHC는 GNSS가 짧게 끊길 때는 효과가 크지만 절대 방향을 알려 주지는 않습니다. GNSS 없이 오래 쓰면 필터가 틀린 heading에 대해 overconfident하게 됩니다.

<br>

- 이 실험의 한계는 다음과 같습니다.
    - 기준이 ground truth가 아니라 폰의 GNSS입니다. 절대 정확도는 판단할 수 없습니다.
    - 주행 1회, 터널 1곳의 결과입니다.
    - 초기 yaw와 mounting angle은 녹화가 끝난 데이터를 한꺼번에 처리해 구했습니다. 실시간으로 동작하려면 이 부분을 바꿔야 합니다.
    - 지구 자전, scale factor error, axis misalignment, GNSS latency, 폰과 뒷바퀴 축 사이의 거리는 모델에 넣지 않았습니다.
    - Injection 후 공분산을 보정하는 reset Jacobian은 단위 행렬로 두었습니다. 한 번에 고치는 자세 오차가 작아 영향이 작습니다.
    - 노이즈 파라미터는 손으로 정했습니다.

<br>

- 다음에 해볼 만한 것은 다음과 같습니다.
    - RTK GNSS로 cm급 ground truth를 만들어 절대 정확도를 평가합니다.
    - 긴 정지 로그로 Allan variance를 구해 $$ \mathbf{Q}_{k} $$를 근거 있는 값으로 정합니다.
    - NHC에 폰과 뒷바퀴 축 사이의 거리를 넣고, 노이즈의 correlation을 고려합니다.
    - 위성별 raw measurement를 사용하는 tightly-coupled 방식으로 확장합니다.

<br>

## **13. 기호 정리**

<br>

| 기호 | 크기 | 의미 | 나오는 곳 |
|---|---|---|---|
| $$ n, b, v $$ | - | navigation(ENU), body(폰), vehicle frame | 3장 |
| $$ \mathbf{C}_{b}^{n} $$ | 3×3 | body → navigation 회전 (자세) | 3장 |
| $$ \mathbf{C}_{b}^{v} $$ | 3×3 | body → vehicle 회전 (mounting angle) | 9장 |
| $$ [\mathbf{a}]_{\times} $$ | 3×3 | skew-symmetric matrix | 3장 |
| $$ \mathrm{Exp}(\boldsymbol{\phi}) $$ | 3×3 | rotation vector의 회전 행렬 | 5장 |
| $$ \tilde{\boldsymbol{\omega}}^{b}, \tilde{\mathbf{f}}^{b} $$ | 3×1 | 자이로, 가속도계 측정값 | 4장 |
| $$ \mathbf{b}_{g}, \mathbf{b}_{a} $$ | 3×1 | 자이로, 가속도계 bias | 4장 |
| $$ \mathbf{g}^{n} $$ | 3×1 | 중력 | 3장 |
| $$ \mathbf{p}, \mathbf{v} $$ | 3×1 | 위치, 속도 (ENU) | 6장 |
| $$ \psi_{0} $$ | 스칼라 | 초기 yaw | 7장 |
| $$ s, \beta $$ | 스칼라 | GNSS 속력, bearing | 7장 |
| $$ \delta\mathbf{x} $$ | 15×1 | error state | 8장 |
| $$ \delta\boldsymbol{\theta} $$ | 3×1 | 자세 오차 (navigation frame) | 8장 |
| $$ \mathbf{F}_{k}, \mathbf{Q}_{k} $$ | 15×15 | 오차 전파 행렬, process noise 공분산 | 8장 |
| $$ \mathbf{P}_{k}, \mathbf{P}'_{k} $$ | 15×15 | 예측, update 오차 공분산 | 8장 |
| $$ \mathbf{H}_{k}, \mathbf{K}_{k}, \mathbf{R}_{k} $$ | - | measurement Jacobian, Kalman gain, 측정 노이즈 공분산 | 8장, 9장 |

<br>

[Optimal State Estimation 글 목차](https://gaussian37.io/autodrive-ose-table/)

<br>
