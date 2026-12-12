"""New native5120 cohort; old094 packets/fixtures keep their original namespace."""
from pathlib import Path
import hashlib,json,math
from particle_sliders.engine import PG_SOURCE_PROFILE, PG_VERSION
PAIRED_CORE='9700a8efb031fb0f52380578ab9a4ec8e9c1393a'
# Fresh paired fits train the joint2 leaderboard winner; the cycle28 profile stays selectable.
JOINT2='particle-joint2-r16-v1'
PAIRED='anima-2b-v2'
PAIRED_PROFILES=(JOINT2,PAIRED)
PAIRED_PG_VERSION = "0.18.0"
PAIRED_PG_SOURCE_PROFILE = f"release-{PAIRED_PG_VERSION}"
PAIRED_INIT='anima-fresh-downQR-sqrt5-bankR2std1-otherKEEP-v1'
JOINT2_INIT='joint2-fresh-downU-sqrt5-bankR2std1-otherKEEP-v1'
PAIRED_INITS={JOINT2:JOINT2_INIT,PAIRED:PAIRED_INIT}
CORE_REVISION='9700a8efb031fb0f52380578ab9a4ec8e9c1393a'
BACKEND='ripple_native'
SOURCE_PROFILE='ripple-native5120-NVFP4-STE-continuous-engine-hndl-pg0160-v1'
INITIALIZATION_POLICY='ripple-host-RMS-QR-zero-up-bank-R2-std1-v1'
PROTOCOL='ripple-engine-native-last-hidden5120-fullvocab-finished-text-v1'
WEIGHT_POLICY='raw-no-weight-EMA'
MODEL='ricursiveAI/Ripple-65B-Preview-NVFP4'
REVISION='99eea4477a001a41b86914e41feb4b2ed86105e5'
DEFAULTS=dict(rank=8,alpha=8.,particles=128,particle_dim=4,response_width=5120,chunk_rows=256,activation='w4a4_ste')

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def paired_profile(options):
    profile = options.get("formulation", options.get("source_profile"))
    return profile if profile in PAIRED_PROFILES else None

def architecture(options):
    paired = paired_profile(options)
    defaults = dict(DEFAULTS, formulation=paired, rank=16, particles=256) if paired else DEFAULTS
    return {key: options.get(key, value) for key, value in defaults.items()}

def profile_options(options):
    paired = architecture(options).get("formulation")
    if paired in PAIRED_PROFILES:
        return paired, PAIRED_INITS[paired], PAIRED_PG_VERSION, PAIRED_PG_SOURCE_PROFILE
    return SOURCE_PROFILE, INITIALIZATION_POLICY, "0.18.0", "release-0.18.0"

def rate_overrides(options):
    values={k:options[k]for k in('lr','d_lr_mult','prior_lr_mult')if k in options}
    if any(type(v)not in(int,float)or not math.isfinite(v)or v<=0 for v in values.values()):raise ValueError('finite positive non-Boolean common rates required')
    return values

def validate_profile(options):
    if 'ema_decay'not in options or options['ema_decay']is not None or options.get('ema')is not None:raise ValueError('explicit ema_decay=None; all weight EMA refused before allocation')
    if(options.get('source_profile'),options.get('initialization_policy'),options.get('pg_version'),options.get('pg_source_profile'),options.get('penalty_input_domain'))!=(*profile_options(options),'continuous'):
        raise ValueError('explicit matching native source, initialization and continuous PG profile required')
    rate_overrides(options)

def validate_options(options,*,training=False):
    allowed=set(DEFAULTS)|{'formulation','cache_dir','cache_manifest_sha256','device'}
    if training:allowed|={'training_file','teacher_cache','steps','batch','seed','ema_decay','source_profile','initialization_policy','pg_version','pg_source_profile','penalty_input_domain','lr','d_lr_mult','prior_lr_mult'}
    if training:validate_profile(options)
    if options.get("formulation") not in (None, *PAIRED_PROFILES):
        raise ValueError("Unknown native training formulation")
    if set(options)-allowed:raise ValueError('unknown Ripple native option; no projection/precision/backend fallback')
    a=architecture(options)
    if a!=(dict(DEFAULTS,formulation=a['formulation'],rank=16,particles=256) if a.get('formulation') in PAIRED_PROFILES else DEFAULTS) or any(type(a[k])is not int for k in('rank','particles','particle_dim','response_width','chunk_rows')):raise ValueError('native projection, response, chunk and activation geometry must match the selected source profile')
    if options.get('device')not in('cpu','cuda:0','cuda:1'):raise ValueError('explicit single execution device required')
    from .ownership import require_owner
    require_owner(options['device'])
    if not isinstance(options.get('cache_manifest_sha256'),str)or len(options['cache_manifest_sha256'])!=64 or any(c not in'0123456789abcdef'for c in options['cache_manifest_sha256']):raise ValueError('exact authenticated full original cache manifest SHA required')
    root=Path(options.get('cache_dir',''))
    if not isinstance(options.get('cache_dir'),str)or not root.is_absolute()or not root.is_dir():raise ValueError('explicit offline full original cache_dir required')
    if training:
        for k,default,low,high in(('steps',32,1,2**31-1),('batch',2,2,512),('seed',7,0,2**63-100)):
            v=options.get(k,default)
            if type(v)is not int or not low<=v<=high:raise ValueError('invalid '+k)
        if not isinstance(options.get('training_file'),str)or not Path(options['training_file']).is_file():raise ValueError('matched local complete token rows required')
        if not isinstance(options.get('teacher_cache'),str)or not Path(options['teacher_cache']).is_absolute():raise ValueError('explicit durable teacher cache required')

def validate_installed_core(paired=False):
    if paired:
        from importlib import metadata
        from particle_sliders import anima_v2
        if metadata.version("transformers") != "4.57.6" or metadata.version("particlegan") != PAIRED_PG_VERSION:
            raise ValueError(f"Ripple paired profiles require Transformers 4.57.6 and ParticleGAN {PAIRED_PG_VERSION}")
        root = Path(anima_v2.__file__).parent
        lock = json.loads(Path(__file__).with_name("paired_core.json").read_text())
        if lock["commit"] != PAIRED_CORE or any(file_hash(root / name) != expected
                                                for name, expected in lock["modules"].items()):
            raise ValueError("Paired joint2/cycle28 core contents differ from the pinned release")
        return

    from importlib import metadata
    lock=json.loads(Path(__file__).with_name('current_core.json').read_text());d=metadata.distribution('particle-sliders-core')
    if d.version!=lock['version']or lock['commit']!=CORE_REVISION:raise ValueError('exact current core 0.18.0 source required')
    for name,sha in lock['checked_api_files'].items():
        source = Path(__file__).with_name(name) if name.startswith('fibo_') else d.locate_file('particle_sliders/'+name)
        if file_hash(source) != sha: raise ValueError('current source differs: ' + name)
    if metadata.version('transformers')!='4.57.6'or metadata.version('particlegan')!=PG_VERSION:raise ValueError('explicit new TF4.57.6/current engine profile required; no old qualification transfer')
