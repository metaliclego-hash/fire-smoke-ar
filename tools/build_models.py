"""炎（高さ1.5m）と煙（床から20cmより上）の AR モデルを作る。

使い方:  py tools/build_models.py
出力:    out/fire.glb, out/fire.usdz, out/smoke.glb, out/smoke.usdz, out/*_preview.png（テクスチャ確認用）

- 炎: 交差させた3枚の板に炎の絵。ボーンを「水平方向の移動」と「横幅の伸縮」だけで動かすので、
       揺らめいても頂点の高さは変わらず、炎の先端は常に 1.50m。
- 煙: 床から 0.20m〜天井 2.40m に半透明の煙の層を重ね、ゆっくり漂わせる。0.20m 未満は何もない。
"""
import io, json, math, os, shutil, struct, sys, tempfile, zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'out')
FPS = 30
LOOP = 4.0                  # 秒。周波数はすべて 1/LOOP の整数倍にしてループを継ぎ目なしにする
FONT = 'C:/Windows/Fonts/BIZ-UDGothicB.ttc'

FLAME_H = 1.50              # 炎の高さ (m)
FLAME_W = 0.95              # 炎の板の幅 (m)
SMOKE_Y0, SMOKE_Y1 = 0.20, 2.40   # 煙の下端・上端 (m)
SMOKE_SIZE = 3.0            # 煙の範囲（正方形の一辺, m）


# ---------------------------------------------------------------- テクスチャ
def fbm(h, w, seed, octaves=5, base=4, tile=False):
    """値ノイズの fBm（0..1）。tile=True で上下左右が継ぎ目なくつながる"""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w))
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        g = rng.random((n + 1, n + 1))
        if tile:
            g[-1, :] = g[0, :]
            g[:, -1] = g[:, 0]
        img = Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
        acc += amp * np.asarray(img, float) / 255
        tot += amp
        amp *= 0.5
    return acc / tot


def flame_texture(seed, W=512, H=1024):
    """炎の絵（RGBA）。下端が床、上端ちょうどに最も高い炎の先がくるように切り詰める"""
    y = np.linspace(1, 0, H)[:, None] * np.ones((1, W))   # 1=上, 0=下
    x = np.linspace(-1, 1, W)[None, :] * np.ones((H, 1))
    rng = np.random.default_rng(seed)
    n = fbm(H, W, seed, 5, 3)
    wob = (fbm(H, 1, seed + 1, 4, 3)[:, :1] - 0.5)        # 高さごとの横ゆらぎ
    xs = x + wob * 0.55 * y                                 # 上ほど大きくうねる
    # 炎の舌の集まり: 中央の1本が最も高く(先端=上端)、左右に低い舌が並んで根元が広くなる
    tongues = [(rng.uniform(-0.06, 0.06), 1.0, 0.42)]
    for cx in (-0.62, -0.38, 0.38, 0.62):
        tongues.append((cx + rng.uniform(-0.06, 0.06), rng.uniform(0.42, 0.62) * (1.25 - abs(cx) * 0.6),
                        rng.uniform(0.22, 0.30)))
    for cx in (-0.18, 0.2):
        tongues.append((cx + rng.uniform(-0.05, 0.05), rng.uniform(0.70, 0.86), rng.uniform(0.26, 0.32)))
    f = np.full((H, W), -1.0)
    for cx, top, wid in tongues:
        t = np.clip(y / top, 0, 1)
        hw = wid * (1 - t) ** 1.25 * (1 + 1.8 * t) * np.clip(y / 0.06, 0, 1) ** 0.5        # 先がとがり、床の所は丸める
        cxx = cx * (1 - 0.35 * t) + rng.uniform(-0.12, 0.12) * t ** 2                                          # 舌は少し中央へ寄って伸びる
        f = np.maximum(f, np.where(y < top, (hw - np.abs(xs - cxx)) / np.maximum(wid, 1e-3), -1))
    f = f + (n - 0.5) * (0.14 + 0.30 * y)
    alpha = f > 0
    # 色: 下の中心ほど白っぽい黄色、外側と上ほど赤
    inner = np.clip(f * 1.4, 0, 1) * (1 - 0.6 * y)
    c_out = np.array([200, 40, 10])
    c_mid = np.array([255, 130, 20])
    c_in = np.array([255, 236, 150])
    t1 = np.clip(inner * 2, 0, 1)[..., None]
    t2 = np.clip(inner * 2 - 1, 0, 1)[..., None]
    rgb = c_out * (1 - t1) + c_mid * t1
    rgb = rgb * (1 - t2) + c_in * t2
    rgb = rgb * (0.85 + 0.3 * n[..., None])
    # 最も高い不透明画素が上端に来るように切り詰め、高さを元の H に戻す
    rows = np.where(alpha.any(1))[0]
    r0 = rows[0]
    rgba = np.dstack([np.clip(rgb, 0, 255), alpha * 255]).astype(np.uint8)[r0:]
    img = Image.fromarray(rgba, 'RGBA').resize((W, H), Image.BILINEAR)
    a = np.asarray(img)[..., 3]
    assert a[:2].max() > 128, '先端が上端に届いていない'
    return img


def smoke_texture(seed, S=512, alpha=0.30, dark=0.42):
    n = fbm(S, S, seed, 5, 4, tile=True)
    n = (n - n.min()) / (n.max() - n.min())
    g = (dark + 0.25 * n) * 255
    a = (alpha * (0.45 + 1.1 * n)).clip(0, 1) * 255
    return Image.fromarray(np.dstack([g, g * 0.98, g * 0.95, a]).astype(np.uint8), 'RGBA')


def label_texture(lines, W=1024, H=256, fg=(255, 255, 255), bg=(20, 20, 20, 235), sizes=None):
    img = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([4, 4, W - 5, H - 5], radius=H // 8, fill=bg)
    sizes = sizes or [int(H * 0.42)] + [int(H * 0.22)] * (len(lines) - 1)
    total = sum(sizes) + 10 * (len(lines) - 1)
    yy = (H - total) / 2
    for s, t in zip(sizes, lines):
        f = ImageFont.truetype(FONT, s)
        w = d.textlength(t, font=f)
        d.text(((W - w) / 2, yy), t, font=f, fill=fg)
        yy += s + 10
    return img


def solid_texture(rgb):
    return Image.new('RGBA', (8, 8), (*rgb, 255))


def png(img):
    b = io.BytesIO()
    img.save(b, 'PNG', optimize=True)
    return b.getvalue()


# ---------------------------------------------------------------- シーン記述
# mesh: dict(name, pts[m], uv(v=0 が画像の上), faces, mat, joints/weights(任意))
# mat:  dict(name, tex(PIL), mode 'MASK'|'BLEND', double)
# anim: ノード名 -> 関数 t -> 位置 (m)

def quad(p0, ux, uy, w, h, flip=False):
    """左下 p0, 右向き ux, 上向き uy のクアッド（表は ux×uy 方向）"""
    p0, ux, uy = map(np.asarray, (p0, ux, uy))
    pts = np.array([p0, p0 + ux * w, p0 + ux * w + uy * h, p0 + uy * h], float)
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    return pts, uv, faces


def two_sided_sign(center, w, h, facing):
    """文字が裏から鏡文字にならないよう、背中合わせの2枚にする。facing は表側の水平向き(単位ベクトル)"""
    fx, fz = facing
    right = np.array([fz, 0, -fx])        # 表から見て右
    up = np.array([0, 1, 0])
    c = np.asarray(center, float)
    a = quad(c - right * w / 2 - up * h / 2 + np.array([fx, 0, fz]) * 0.002, right, up, w, h)
    b = quad(c + right * w / 2 - up * h / 2 - np.array([fx, 0, fz]) * 0.002, -right, up, w, h)
    return [a, b]


# ---------------------------------------------------------------- 炎
N_PLANE = 3
J_H = np.linspace(0, FLAME_H, 6)          # 各板のボーンの高さ
FREQ = [1.25, 1.75, 2.5]                  # Hz（1/LOOP の整数倍）


def flame_joint_pose(p, k, t):
    """板 p・ボーン k の (dx, dz, sx)。高さ方向には一切動かさない"""
    h = J_H[k] / FLAME_H
    ph = p * 2.1 + 0.7
    lag = -k * 0.55                        # 下から上へ波が伝わる
    amp = 0.075 * h ** 1.4
    s1 = math.sin(2 * math.pi * FREQ[0] * t + ph + lag)
    s2 = math.sin(2 * math.pi * FREQ[1] * t + ph * 1.7 + lag * 1.3)
    s3 = math.sin(2 * math.pi * FREQ[2] * t + ph * 0.6 + lag * 0.8)
    dx = amp * (0.6 * s1 + 0.4 * s3)
    dz = amp * 0.6 * s2
    sx = 1 + (0.03 + 0.10 * h) * (0.6 * s2 + 0.4 * math.sin(2 * math.pi * FREQ[2] * t + ph + lag * 1.5))
    return dx, dz, sx


def build_fire():
    mats = []
    meshes = []
    joints = ['Root'] + [f'Root/P{p}J{k}' for p in range(N_PLANE) for k in range(len(J_H))]
    jrest = [np.zeros(3)] + [np.array([0, J_H[k], 0]) for p in range(N_PLANE) for k in range(len(J_H))]
    COLS, ROWS = 8, 30
    for p in range(N_PLANE):
        tex = flame_texture(11 + p * 7)
        tex.save(os.path.join(OUT, f'fire_tex{p}_preview.png'))
        mats.append(dict(name=f'Flame{p}', tex=tex, mode='MASK', double=True))
        ang = math.pi * p / N_PLANE
        ux = np.array([math.cos(ang), 0, -math.sin(ang)])
        w = FLAME_W * (1.0 if p == 0 else 0.9)
        gx, gy = np.meshgrid(np.linspace(0, 1, COLS + 1), np.linspace(0, 1, ROWS + 1))
        gx, gy = gx.reshape(-1), gy.reshape(-1)
        pts = (gx[:, None] - 0.5) * w * ux + gy[:, None] * FLAME_H * np.array([0, 1, 0])
        uv = np.stack([gx, 1 - gy], 1)
        faces = []
        for r in range(ROWS):
            for c in range(COLS):
                i = r * (COLS + 1) + c
                faces += [[i, i + 1, i + COLS + 2], [i, i + COLS + 2, i + COLS + 1]]
        # 高さで隣り合う2本のボーンに線形に割り当てる
        s = gy * (len(J_H) - 1)
        k0 = np.minimum(np.floor(s).astype(int), len(J_H) - 2)
        f = s - k0
        base = 1 + p * len(J_H)
        jidx = np.stack([base + k0, base + k0 + 1, np.zeros_like(k0), np.zeros_like(k0)], 1)
        jw = np.stack([1 - f, f, np.zeros_like(f), np.zeros_like(f)], 1)
        meshes.append(dict(name=f'Flame{p}', pts=pts, uv=uv, faces=np.array(faces), mat=p, joints=jidx, weights=jw))

    def pose(t):
        out = [(np.zeros(3), np.ones(3))]
        for p in range(N_PLANE):
            for k in range(len(J_H)):
                dx, dz, sx = flame_joint_pose(p, k, t)
                out.append((np.array([dx, J_H[k], dz]), np.array([sx, 1, sx])))
        return out

    # 高さの目盛り（炎の右横 0.75m に立てたポールと 1.5m の表示）
    pole_x = 0.75
    mats.append(dict(name='Pole', tex=pole_texture(), mode='MASK', double=False))
    for i, ang in enumerate([0, math.pi / 2, math.pi, 3 * math.pi / 2]):
        n = np.array([math.sin(ang), 0, math.cos(ang)])
        r = np.array([math.cos(ang), 0, -math.sin(ang)])
        c = np.array([pole_x, 0, 0]) + n * 0.015
        pts, uv, fc = quad(c - r * 0.015, r, [0, 1, 0], 0.03, FLAME_H)
        meshes.append(dict(name=f'Pole{i}', pts=pts, uv=uv, faces=fc, mat=len(mats) - 1))
    mats.append(dict(name='Label', tex=label_texture(['1.5m', '消火器で消せる炎の高さの目安']), mode='MASK', double=False))
    for i, (pts, uv, fc) in enumerate(two_sided_sign([pole_x + 0.32, FLAME_H + 0.07, 0], 0.56, 0.14, (0, 1))):
        meshes.append(dict(name=f'Label{i}', pts=pts, uv=uv, faces=fc, mat=len(mats) - 1))
    return dict(mats=mats, meshes=meshes, joints=joints, jrest=jrest, pose=pose, nodes={})


def pole_texture():
    """10cm ごとの赤白、上端 1.5m の位置まで"""
    H = 600
    img = np.zeros((H, 8, 4), np.uint8)
    for i in range(H):
        seg = int(i / H * 15)
        img[i] = (230, 40, 30, 255) if seg % 2 == 0 else (250, 250, 250, 255)
    return Image.fromarray(img, 'RGBA')


# ---------------------------------------------------------------- 煙
def build_smoke():
    mats, meshes, nodes = [], [], {}
    S = SMOKE_SIZE
    big = S + 0.6                             # 漂わせても端が見えないよう少し大きく
    layers = np.round(np.arange(SMOKE_Y0, SMOKE_Y1 + 1e-6, 0.10), 3)
    # テクスチャは「最下層（濃い・境目をはっきり）」と「それより上」の2枚を共用してファイルを軽くする
    for i, (a, d) in enumerate([(0.55, 0.38), (0.20, 0.45)]):
        tex = smoke_texture(100 + i, alpha=a, dark=d)
        tex.save(os.path.join(OUT, f'smoke_tex{i}_preview.png'))
        mats.append(dict(name=f'Smoke{i}', tex=tex, mode='BLEND', double=True))
    for i, y in enumerate(layers):
        pts, uv, fc = quad([-big / 2, 0, big / 2], [1, 0, 0], [0, 0, -1], big, big)
        uv = uv * 2 + [(i * 0.37) % 1, (i * 0.61) % 1]   # 層ごとに模様をずらす
        node = f'Layer{i}'
        meshes.append(dict(name=node, pts=pts, uv=uv, faces=fc, mat=0 if i == 0 else 1, node=node))
        ph = i * 1.3
        nodes[node] = (lambda t, y=y, ph=ph: np.array([0.12 * math.sin(2 * math.pi * 0.25 * t + ph),
                                                       y, 0.10 * math.cos(2 * math.pi * 0.25 * t + ph * 0.7)]))
    # 外から見たときの煙の側面
    side = smoke_texture(300, alpha=0.40, dark=0.42)
    mats.append(dict(name='SmokeSide', tex=side, mode='BLEND', double=True))
    h = SMOKE_Y1 - SMOKE_Y0
    for k, (p0, ux) in enumerate([([-S / 2, SMOKE_Y0, S / 2], [1, 0, 0]), ([S / 2, SMOKE_Y0, S / 2], [0, 0, -1]),
                                  ([S / 2, SMOKE_Y0, -S / 2], [-1, 0, 0]), ([-S / 2, SMOKE_Y0, -S / 2], [0, 0, 1])]):
        pts, uv, fc = quad(p0, ux, [0, 1, 0], S, h)
        meshes.append(dict(name=f'Side{k}', pts=pts, uv=uv * [2, 1.5], faces=fc, mat=len(mats) - 1))
    # 床から20cmの線（黄色）と表示板
    mats.append(dict(name='Line', tex=solid_texture((255, 210, 0)), mode='MASK', double=True))
    t = 0.012
    for k, (p0, ux) in enumerate([([-S / 2, SMOKE_Y0 - t, S / 2], [1, 0, 0]), ([S / 2, SMOKE_Y0 - t, S / 2], [0, 0, -1]),
                                  ([S / 2, SMOKE_Y0 - t, -S / 2], [-1, 0, 0]), ([-S / 2, SMOKE_Y0 - t, -S / 2], [0, 0, 1])]):
        pts, uv, fc = quad(np.array(p0) + np.cross([0, 1, 0], ux) * 0.003, ux, [0, 1, 0], S, t)
        meshes.append(dict(name=f'Line{k}', pts=pts, uv=uv, faces=fc, mat=len(mats) - 1))
    mats.append(dict(name='Label', tex=label_texture(['床から20cm', 'この下の低い姿勢で避難（四つんばい・ほふく）']), mode='MASK', double=False))
    for i, (pts, uv, fc) in enumerate(two_sided_sign([0, 0.105, S / 2 + 0.03], 0.62, 0.155, (0, 1))):
        meshes.append(dict(name=f'Label{i}', pts=pts, uv=uv, faces=fc, mat=len(mats) - 1))
    return dict(mats=mats, meshes=meshes, joints=None, nodes=nodes)


# ---------------------------------------------------------------- GLB
def write_glb(path, sc):
    bin_ = bytearray()
    views, accs = [], []

    def view(data, target=None):
        while len(bin_) % 4:
            bin_.append(0)
        v = {'buffer': 0, 'byteOffset': len(bin_), 'byteLength': len(data)}
        bin_.extend(data)
        if target:
            v['target'] = target
        views.append(v)
        return len(views) - 1

    def acc(arr, ctype, typ, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        a = {'bufferView': view(arr.tobytes(), target), 'componentType': ctype, 'count': int(arr.shape[0]), 'type': typ}
        if minmax:
            a['min'] = arr.min(0).tolist()
            a['max'] = arr.max(0).tolist()
        accs.append(a)
        return len(accs) - 1

    F, U16, U32 = 5126, 5123, 5125
    images = [{'bufferView': view(png(m['tex'])), 'mimeType': 'image/png'} for m in sc['mats']]
    textures = [{'source': i, 'sampler': 0} for i in range(len(images))]
    materials = []
    for i, m in enumerate(sc['mats']):
        mt = {'name': m['name'], 'pbrMetallicRoughness': {'baseColorTexture': {'index': i}, 'metallicFactor': 0, 'roughnessFactor': 1},
              'alphaMode': m['mode'], 'doubleSided': m['double'], 'extensions': {'KHR_materials_unlit': {}}}
        if m['mode'] == 'MASK':
            mt['alphaCutoff'] = 0.5
        materials.append(mt)

    nodes, meshes, roots, skins = [], [], [], []
    animations_s, animations_c = [], []
    N = int(round(LOOP * FPS))
    times = np.arange(N + 1, dtype=np.float32) / FPS
    a_t = acc(times[:, None], F, 'SCALAR', None, True)

    if sc['joints']:
        J = sc['joints']
        for i, jn in enumerate(J):
            nd = {'name': jn.split('/')[-1], 'translation': sc['jrest'][i].tolist()}
            if i == 0:
                nd['children'] = list(range(1, len(J)))
            nodes.append(nd)
        roots.append(0)
        ibm = []
        for r in sc['jrest']:
            m = np.eye(4)
            m[:3, 3] = -r
            ibm.append(m.T.reshape(-1))
        skins.append({'joints': list(range(len(J))), 'inverseBindMatrices': acc(np.array(ibm, np.float32), F, 'MAT4'), 'skeleton': 0})
        frames = [sc['pose'](float(t) % LOOP) for t in times]
        for i in range(1, len(J)):
            for chan, k in (('translation', 0), ('scale', 1)):
                data = np.array([fr[i][k] for fr in frames], np.float32)
                animations_s.append({'input': a_t, 'output': acc(data, F, 'VEC3'), 'interpolation': 'LINEAR'})
                animations_c.append({'sampler': len(animations_s) - 1, 'target': {'node': i, 'path': chan}})

    for m in sc['meshes']:
        attrs = {'POSITION': acc(m['pts'].astype(np.float32), F, 'VEC3', 34962, True),
                 'TEXCOORD_0': acc(m['uv'].astype(np.float32), F, 'VEC2', 34962)}
        if 'joints' in m:
            attrs['JOINTS_0'] = acc(m['joints'].astype(np.uint16), U16, 'VEC4', 34962)
            attrs['WEIGHTS_0'] = acc(m['weights'].astype(np.float32), F, 'VEC4', 34962)
        meshes.append({'name': m['name'], 'primitives': [{'attributes': attrs, 'material': m['mat'],
                       'indices': acc(m['faces'].reshape(-1).astype(np.uint32), U32, 'SCALAR', 34963)}]})
        nd = {'name': m['name'], 'mesh': len(meshes) - 1}
        if 'joints' in m:
            nd['skin'] = 0
        nodes.append(nd)
        roots.append(len(nodes) - 1)
        if m.get('node'):
            # ノード位置のアニメ: メッシュは原点基準、位置はノードの translation で与える
            fn = sc['nodes'][m['node']]
            data = np.array([fn(float(t) % LOOP) for t in times], np.float32)
            nd['translation'] = data[0].tolist()
            animations_s.append({'input': a_t, 'output': acc(data, F, 'VEC3'), 'interpolation': 'LINEAR'})
            animations_c.append({'sampler': len(animations_s) - 1, 'target': {'node': len(nodes) - 1, 'path': 'translation'}})

    gltf = {
        'asset': {'version': '2.0', 'generator': 'fire-smoke-ar build_models.py'},
        'extensionsUsed': ['KHR_materials_unlit'],
        'scene': 0, 'scenes': [{'nodes': roots}],
        'nodes': nodes, 'meshes': meshes, 'materials': materials, 'textures': textures, 'images': images,
        'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}],
        'animations': [{'name': 'loop', 'samplers': animations_s, 'channels': animations_c}],
        'accessors': accs, 'bufferViews': views, 'buffers': [{'byteLength': 0}],
    }
    if skins:
        gltf['skins'] = skins
    while len(bin_) % 4:
        bin_.append(0)
    gltf['buffers'][0]['byteLength'] = len(bin_)
    js = json.dumps(gltf, separators=(',', ':'), ensure_ascii=False).encode()
    js += b' ' * ((4 - len(js) % 4) % 4)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_)))
        f.write(struct.pack('<II', len(js), 0x4E4F534A) + js)
        f.write(struct.pack('<II', len(bin_), 0x004E4942) + bytes(bin_))
    print(f'{path}: {os.path.getsize(path) / 1e6:.2f} MB')


# ---------------------------------------------------------------- USDZ
def write_usdz(path, sc):
    from pxr import Usd, UsdGeom, UsdSkel, UsdShade, Sdf, Gf, Vt, UsdUtils
    CM = 100.0                                  # USD は wakaoshiAR2 と同じく cm 単位
    work = tempfile.mkdtemp(prefix='usdz_')
    name = os.path.splitext(os.path.basename(path))[0]
    usdc = os.path.join(work, f'{name}.usdc')
    stage = Usd.Stage.CreateNew(usdc)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    nf = int(round(LOOP * FPS))
    stage.SetTimeCodesPerSecond(FPS)
    stage.SetFramesPerSecond(FPS)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(nf)
    root = UsdGeom.Xform.Define(stage, '/Root')
    stage.SetDefaultPrim(root.GetPrim())
    UsdSkel.Root.Define(stage, '/Root/Model')

    mats = []
    for i, m in enumerate(sc['mats']):
        fn = f'{name}_{i}.png'
        m['tex'].save(os.path.join(work, fn))
        p = f'/Root/Model/Materials/{m["name"]}'
        mat = UsdShade.Material.Define(stage, p)
        st = UsdShade.Shader.Define(stage, f'{p}/UV')
        st.CreateIdAttr('UsdPrimvarReader_float2')
        st.CreateInput('varname', Sdf.ValueTypeNames.String).Set('st')
        tx = UsdShade.Shader.Define(stage, f'{p}/Tex')
        tx.CreateIdAttr('UsdUVTexture')
        tx.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(fn)
        tx.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(st.CreateOutput('result', Sdf.ValueTypeNames.Float2))
        wrap = 'repeat' if m['mode'] == 'BLEND' else 'clamp'
        tx.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set(wrap)
        tx.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set(wrap)
        rgb = tx.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        a = tx.CreateOutput('a', Sdf.ValueTypeNames.Float)
        s = UsdShade.Shader.Define(stage, f'{p}/Surface')
        s.CreateIdAttr('UsdPreviewSurface')
        # wakaoshiAR2 と同じく発光ではなく diffuse で色を出す（発光はカメラ映像に加算されて白っぽくなる）
        s.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
        s.CreateInput('opacity', Sdf.ValueTypeNames.Float).ConnectToSource(a)
        if m['mode'] == 'MASK':
            s.CreateInput('opacityThreshold', Sdf.ValueTypeNames.Float).Set(0.5)
        s.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0)
        s.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.0)
        mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), 'surface')
        mats.append(mat)

    skel = None
    if sc['joints']:
        skel = UsdSkel.Skeleton.Define(stage, '/Root/Model/Skel')
        J = sc['joints']
        skel.CreateJointsAttr(Vt.TokenArray(J))
        bind = [Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(*(r * CM).tolist())) for r in sc['jrest']]
        skel.CreateBindTransformsAttr(Vt.Matrix4dArray(bind))
        skel.CreateRestTransformsAttr(Vt.Matrix4dArray(bind))
        anim = UsdSkel.Animation.Define(stage, '/Root/Model/Skel/Anim')
        anim.CreateJointsAttr(Vt.TokenArray(J))
        ta, ra, sa = anim.CreateTranslationsAttr(), anim.CreateRotationsAttr(), anim.CreateScalesAttr()
        for f in range(nf + 1):
            ps = sc['pose']((f / FPS) % LOOP)
            ta.Set(Vt.Vec3fArray([Gf.Vec3f(*(tr * CM).tolist()) for tr, _ in ps]), f)
            ra.Set(Vt.QuatfArray([Gf.Quatf(1, 0, 0, 0)] * len(ps)), f)
            sa.Set(Vt.Vec3hArray([Gf.Vec3h(*[float(v) for v in s]) for _, s in ps]), f)
        UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])

    for m in sc['meshes']:
        parent = '/Root/Model'
        if m.get('node'):
            x = UsdGeom.Xform.Define(stage, f'/Root/Model/{m["node"]}X')
            op = x.AddTranslateOp()
            fn = sc['nodes'][m['node']]
            for f in range(nf + 1):
                op.Set(Gf.Vec3d(*(fn((f / FPS) % LOOP) * CM).tolist()), f)
            parent = str(x.GetPath())
        mesh = UsdGeom.Mesh.Define(stage, f'{parent}/{m["name"]}')
        pts = m['pts'] * CM
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(m['faces'])))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(m['faces'].reshape(-1).astype(int).tolist()))
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(sc['mats'][m['mat']]['double'])
        # 揺れで少しはみ出しても消えないよう境界を広めにとる
        lo, hi = pts.min(0) - 20, pts.max(0) + 20
        mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*lo.tolist()), Gf.Vec3f(*hi.tolist())]))
        uv = m['uv'].copy()
        uv[:, 1] = 1 - uv[:, 1]                 # glTF は v=0 が画像の上、USD は t=0 が下
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
        if 'joints' in m:
            b = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
            b.CreateSkeletonRel().SetTargets([skel.GetPath()])
            b.CreateGeomBindTransformAttr(Gf.Matrix4d(1))
            b.CreateJointIndicesPrimvar(False, 4).Set(Vt.IntArray(m['joints'].reshape(-1).astype(int).tolist()))
            b.CreateJointWeightsPrimvar(False, 4).Set(Vt.FloatArray(m['weights'].reshape(-1).astype(float).tolist()))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mats[m['mat']])

    stage.GetRootLayer().Save()
    if os.path.exists(path):
        os.remove(path)
    ok = UsdUtils.CreateNewARKitUsdzPackage(Sdf.AssetPath(usdc), path)
    shutil.rmtree(work, ignore_errors=True)
    print(f'{path}: {"ok" if ok else "FAILED"} ({os.path.getsize(path) / 1e6:.2f} MB)')
    check_usdz(path)


def check_usdz(path):
    """USD 標準バリデータ + ARKit の USDZ 要件（無圧縮・64バイト境界・先頭が usdc）"""
    from pxr import Usd, UsdValidation
    problems = []
    ctx = UsdValidation.ValidationContext(UsdValidation.ValidationRegistry().GetOrLoadAllValidators())
    for e in ctx.Validate(Usd.Stage.Open(path)):
        problems.append(f'{e.GetName()}: {e.GetMessage()[:200]}')
    raw = open(path, 'rb').read()
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        if not infos[0].filename.endswith('.usdc'):
            problems.append('first file is not the usdc layer')
        for i in infos:
            if i.compress_type != zipfile.ZIP_STORED:
                problems.append(f'{i.filename}: compressed')
            n, e = struct.unpack('<HH', raw[i.header_offset + 26:i.header_offset + 30])
            if (i.header_offset + 30 + n + e) % 64:
                problems.append(f'{i.filename}: not 64-byte aligned')
    for p in problems:
        print('  ', p)
    print('  USDZ check:', 'PASS' if not problems else 'FAIL')


def check_fire_height(sc):
    """全フレームで炎の板の頂点の高さが変わらないこと・最高点が 1.50m であることを確かめる"""
    worst, top = 0.0, 0.0
    for f in range(int(LOOP * FPS) + 1):
        ps = sc['pose'](f / FPS)
        for m in sc['meshes']:
            if 'joints' not in m:
                continue
            P = np.zeros_like(m['pts'])
            for k in range(2):
                tr = np.array([ps[j][0] for j in m['joints'][:, k]])
                s = np.array([ps[j][1] for j in m['joints'][:, k]])
                rest = np.array([sc['jrest'][j] for j in m['joints'][:, k]])
                P += m['weights'][:, k:k + 1] * (tr + s * (m['pts'] - rest))
            worst = max(worst, np.abs(P[:, 1] - m['pts'][:, 1]).max())
            top = max(top, P[:, 1].max())
    print(f'  炎: 高さの変化 最大 {worst * 1000:.3f} mm / 最高点 {top:.3f} m')


def add_back_faces(sc):
    """両面表示の設定(doubleSided)に頼らず、裏向きの面を実際に足す。
    AR Quick Look は doubleSided が効かないことがあり、煙の層を下から見上げると消えていた。
    頂点も複製するのは、表裏で頂点を共有すると法線が打ち消し合ってライティングが崩れるため。"""
    for m in sc['meshes']:
        if not sc['mats'][m['mat']]['double']:
            continue
        n = len(m['pts'])
        m['pts'] = np.concatenate([m['pts'], m['pts']])
        m['uv'] = np.concatenate([m['uv'], m['uv']])
        m['faces'] = np.concatenate([m['faces'], m['faces'][:, ::-1] + n])
        if 'joints' in m:
            m['joints'] = np.concatenate([m['joints'], m['joints']])
            m['weights'] = np.concatenate([m['weights'], m['weights']])
    for mt in sc['mats']:
        mt['double'] = False
    return sc


def main():
    os.makedirs(OUT, exist_ok=True)
    fire = build_fire()
    check_fire_height(fire)
    add_back_faces(fire)
    write_glb(os.path.join(OUT, 'fire.glb'), fire)
    write_usdz(os.path.join(OUT, 'fire.usdz'), fire)
    smoke = add_back_faces(build_smoke())
    write_glb(os.path.join(OUT, 'smoke.glb'), smoke)
    write_usdz(os.path.join(OUT, 'smoke.usdz'), smoke)


if __name__ == '__main__':
    main()
