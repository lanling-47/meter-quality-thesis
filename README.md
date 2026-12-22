# 算法、论文与运行说明

本目录可独立复制，请保留子目录的相对位置。论文原始 PDF 的 SHA-256 为 `FA47E3F5AB295660C0B0F05B89E01CD2E48F42BBE0300B96D262C776963E8A45`。打包时从编译记录和 Biber 数据源提取了 72 个源码与资源文件，清空封面身份字段并删除盲审版未显示的致谢人名。独立编译后的版面文本与原稿逐页提取结果一致。LaTeX 工程仅覆盖本次盲审版本。

## 可直接核验的内容

在此目录执行，建议使用 Python 3.11 或 3.12 的独立虚拟环境。首次安装依赖需使用可用的软件源。

```bash
python checks/verify.py
python -m pip install -r requirements.txt
python checks/batch_auc.py
python checks/smoke.py
cd meter-quality-system
python -m pytest -q tests
python -m uvicorn remf_main:app --host 127.0.0.1 --port 8000
```

- **标准库复算**　[verify.py](checks/verify.py) 从冻结预测重算首位、前二、NLL、候选清单及固定名额命中。另附每连续 5 台选 1 台的探索性时序回放，其结果单列于 [CSV](checks/复核时点回放.csv)，不将其作为现场试验或已写入原稿的结果。时点表只保留虚拟编号和整体平移后的相对时间。
- **检前风险**　[batch_auc.py](checks/batch_auc.py) 对冻结预测进行同批配对、整批重抽样和超几何分布卷积。四个目标分别排序，名单不能合计。网络对任一异常的全局前 500 台命中 217 台，每批选四台为 152 台。显示的总体 / 同批 AUC 为 0.7306 / 0.4931。
- **推理检查**　[smoke.py](checks/smoke.py) 使用构造输入执行 CPU 检前、检后、独立树复核，检查概率和、检前输入隔离、显示质量守恒和清单。加载时校验模型文件摘要。
- **工作台**　访问 http://127.0.0.1:8000/ 。未附完整演示输入时默认进入空白企业采集区。请在测试工作区使用脱敏材料。当前分支交付源码与模型，未附操作系统安装包。运行时状态写入本地 .remf_state，换工作区请指定独立的 REMF_STATE_DIR。
- **本地验收**　无完整演示数据时，本次运行 55 项通过、40 项依赖该文件的测试跳过。使用本地单独保管的配套 demo.csv 时 95 项全部通过。另有 9 项通信与显示生成测试通过。完整演示文件需与 contract.json 的 demo_sha256 相符，放入 meter-quality-system/remf_app/research_bundle/ 后可独立运行 [逐台验收](outputs/thesis_v73_20261214/analysis/accept_v73.py)。本次 [验收摘要](checks/software_acceptance.json) 覆盖检前 2,500 台、检后 189 台。验收核对软件一致性，未新增独立评价样本。
- **论文重编译**　安装 XeLaTeX、Biber、latexmk、Perl、模板所需宏包及中文字体，进入 ZJUThesisTemplate，运行 `latexmk -xelatex -interaction=nonstopmode -halt-on-error zjuthesis.tex`，输出为 out/zjuthesis.pdf。本次已用 Windows MiKTeX 验证。不同机器的字体和 PDF 时间戳可能不同。

## 算法与章节对照

| 章节 | 算法实现 | 实验依据 |
|---|---|---|
| 第 2 章 | [回流焊匹配](meter-quality-system/experiments/meter_generator_reflow_v73/reflow_source.py)、[履历与干预生成](meter-quality-system/experiments/meter_generator_reflow_v73/generator.py)、[显示](meter-quality-system/experiments/meter_generator_reflow_v73/display.py)、[通信](meter-quality-system/experiments/meter_generator_reflow_v73/communication.py) | [协议与数据摘要](outputs/meter_samples_reflow_v73_20261214/) |
| 第 3 章 | [网络](meter-quality-system/experiments/meter_generator_reflow_v73/deep_v7.py)、[证据学习](meter-quality-system/experiments/meter_generator_reflow_v73/evidence_v7.py)、[训练](meter-quality-system/experiments/meter_generator_reflow_v73/train_v7.py)、[归一化与类别修正](meter-quality-system/experiments/meter_display_repair_v73/fit_repair.py)、[重排回放](meter-quality-system/experiments/meter_display_repair_v73/replay_repair.py) | [原模型结果](outputs/thesis_v73_20261214/analysis/metrics.csv)、[分期结构对照](outputs/thesis_revision_20261215/analysis/supplement_metrics.csv) |
| 第 4、5 章 | [计量先导试验](outputs/meter_risk_design_20261124/pilot.py)、[名额分解](outputs/thesis_revision_20261215/analysis/recheck.py)、[链速敏感性](outputs/thesis_reflow_20261217/frozen_risk.py) | [检前结果](outputs/thesis_v73_20261214/analysis/risk_metrics.csv)、[链速统计](outputs/thesis_reflow_20261217/speed_summary.csv) |
| 第 5 章电锤 | [软先验网络](archive/experiments_history/thesis_experiments_20261026/bosch_physics_network.py)、[工位评价](archive/experiments_history/thesis_experiments_20261026/evaluate_bosch_physics_network.py)、[真实记录审计](outputs/bosch_research_20261215/)、[条件模拟](outputs/bosch_followup_v2_20261215/simulate.py) | [各模型汇总](archive/experiments_history/thesis_experiments_20261026/bosch_mechanism_network/metrics_summary.csv) |
| 第 6 章 | [推理服务](meter-quality-system/remf_app/research_runtime.py)、[企业采集](meter-quality-system/remf_app/capture.py)、[设备归档](meter-quality-system/remf_app/telemetry.py)、[页面与接口](meter-quality-system/remf_app/web.py) | [模型协议](meter-quality-system/remf_app/research_bundle/contract.json)、[测试代码](meter-quality-system/tests/) |

### 版本区别

工作台采用 Meter-v7.3-20261214。检前输入 36 项原始制造字段，生成两项计量派生量，检后增加 12 项首检观测。三组种子为 17、43、101。主模型在输出记录中以 debias 表示重排前、Hybrid 表示重排后。两者在 189 台单因样本上均首位命中 162 台，NLL 由 0.3789 降至 0.3323，重排后前二覆盖 188 台。独立树结果只使用首检信息。实际工作台采用固定九维显示重排，七维接线参数试验见 [topology.py](outputs/thesis_revision_20261215/analysis/topology.py)。[分期实验](outputs/thesis_revision_20261215/analysis/experiment.py) 与 [滚动时段](outputs/thesis_revision_20261215/analysis/rolling.py) 另用各自的选型协议，不能替换原部署分数。

### 完整重训的输入限制

归档提供方法实现、原协议、主模型权重、半合成样本的冻结预测和汇总指标。未附带电表生产原表、原始工作簿及设备布局原件、完整生成履历、博世 MES 与维修明细、博世逐台预测及中间训练缓存。企业数据采集目录内的 XLSX 是空白模板。模型支持直接推理，但不能仅据本分支恢复企业数据或从零重训全部实验。

原生成入口 reproduce.py 需提供四测点工作簿、设备布局、旧版对照数据和 outputs/meter_samples_v6_20261116/sources 中的三份授权资料。完整重训与扩展回放还依赖对应的原始实验目录、训练计划及中间权重。原研究环境信息保留在 [train_protocol.json](outputs/meter_display_model_repair_20261214/train_protocol.json)。requirements.txt 面向运行与复核，未锁定全部历史训练环境。建议在独立副本中执行研究脚本，部分脚本会生成同名表格。SHA256SUMS 记录交付文件的初始摘要。
