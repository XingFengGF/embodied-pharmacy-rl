# CREDITS — 素材来源、作者与许可证

## 1. 已下载并实际使用

### Grab3D — Pharmacy Shelf (`pharmacy-shelf-boxes`)
- 来源页：https://grab3d.com/models/furniture/pharmacy-shelf-boxes/
- 作者：Grab3D（https://grab3d.com/）
- 许可证：**CC0-1.0**（公有领域，无需署名；保留本记录以示来源）
- 许可证文件：`raw\grab3d_pharmacy_shelf_boxes\LICENSE.txt`
- 原始规格：1.512 × 0.458 × 2.27 m，17,496 三角面，2K PBR（baseColor / roughness / metallic / normal），风格化药盒/药瓶
- 原始文件（保留）：`raw\grab3d_pharmacy_shelf_boxes\pharmacy-shelf-boxes.glb`、`pharmacy-shelf-boxes.blend`、`metadata.json`、`manifest.json`
- 本项目用途：作为店内装饰货架（`decor_shelf`），视觉网格烘焙为单张 2K baseColor 贴图后导出为 `assets\visual\decor_shelf.obj`；碰撞体为简化 box。

## 2. 待手动下载（Sketchfab，本机无 API token）

以下模型在 Sketchfab 公共 API 中已核实：`isDownloadable=true`，许可证均为 **CC Attribution 4.0 (CC-BY 4.0)**（https://creativecommons.org/licenses/by/4.0/）。
**如果后续把这些模型或其派生物（减面/烘焙贴图）加入交付物，必须保留以下署名：**

| 模型 | 作者 | uid | 面数 | 页面 URL | 期望文件名（放到 `raw\sketchfab\`） |
| --- | --- | --- | --- | --- | --- |
| Metaretail: Farmacia Layout | vmmaniac | d1159fb3d6844edb9a87db02a22bfafa | 373,661 | https://sketchfab.com/3d-models/none-d1159fb3d6844edb9a87db02a22bfafa | `farmacia_layout.zip` |
| Metaretail: Farmacia - Visual Merchandising | vmmaniac | ebf2eb9decc7460e9b04ff8aee6ddbc0 | 193,274 | https://sketchfab.com/3d-models/none-ebf2eb9decc7460e9b04ff8aee6ddbc0 | `visual_merchandising.zip` |
| Metaretail: Mueble Farmacia Linden PRODUCTO | vmmaniac | 58b545ded60f40af91918e323ead239c | 26,875 | https://sketchfab.com/3d-models/none-58b545ded60f40af91918e323ead239c | `linden_producto.zip` |
| Metaretail: Farmacia mobiliario（可选） | vmmaniac | 5e2e0fbbb3ee4795b8d310b618380ce3 | 187,934 | https://sketchfab.com/3d-models/none-5e2e0fbbb3ee4795b8d310b618380ce3 | `farmacia_mobiliario.zip` |
| 3D MIRIA FARMA SHOPPING（可选） | ricfoz | 2a0f4b0f6e144ad89fd021a1a339fa86 | 1,117,580 | https://sketchfab.com/3d-models/none-2a0f4b0f6e144ad89fd021a1a339fa86 | `miria_farma.zip` |
| Metaretail: Farmacia Frenadol Plv（仅参考，含真实商标，不入场景） | vmmaniac | c186caee3b144e0ca8c0c75548657ae0 | 130,798 | https://sketchfab.com/3d-models/none-c186caee3b144e0ca8c0c75548657ae0 | — |
| Metaretail: Expositor Farmacia guía con Vicks（仅参考，含真实商标，不入场景） | vmmaniac | 449dde83938b41a48183db220855bc04 | 29,996 | https://sketchfab.com/3d-models/none-449dde83938b41a48183db220855bc04 | — |

- 下载方式：登录 Sketchfab → 打开上表 URL → Download 3D Model → 选 **glTF**（或 Original）→ 重命名为“期望文件名”放入 `raw\sketchfab\`。
- 也可用脚本：`python scripts\sketchfab_download.py <token>`（token 来自 https://sketchfab.com/settings/password）。
- 禁用素材：Farmácia Convencional 100m²（CC-BY-NC，非商用）——未下载、未使用。
- 注意：Frenadol / Vicks 含真实药品商标，本项目只做参考，不把其贴图用到生成的药盒上。

## 3. 本项目程序化生成（无第三方版权）

以下内容全部由 `scripts\gen_textures.py`、`scripts\build_assets.py`、`scripts\build_mjcf.py` 生成，可重跑：

- 店面建筑件：`floor` / `ceiling` / `wall_*` / `shelf_group_01..04` / `counter` / `cabinet` / `sign_pharmacy` / `light_fixture`
- 药盒与药瓶视觉网格：`medicine_box_01..06`、`medicine_bottle_01..04`（尺寸与贴图见 `scene_meta.json`）
- 贴图：`assets\visual\textures\*.png`，全部 ≤2K PNG；药盒/药瓶贴图为自绘通用风格化标签（文字为通用英文品类词，如 VITAMIN C / PAIN RELIEF，无任何真实品牌商标）
- 碰撞体：`assets\collision\*.obj`，全部为简化 box / cylinder

## 4. 工具

- Blender 5.3.1（GPL，仅用于离线生成与导出，不随资产分发）
- Pillow 13.0.0（MIT，生成贴图）
- MotrixSim SDK 1.0.0（Apache-2.0，仅本机验证用）
