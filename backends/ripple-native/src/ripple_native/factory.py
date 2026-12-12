"""Current continuous5120 public lifecycle; optimizer and formulation come from ParticleGAN."""
from copy import deepcopy
from pathlib import Path
import torch
from particle_sliders.lifecycle import Binding,Capabilities,SessionConfig,read_packet
from particle_sliders.response import ResponseBackend,ResponseCapabilities
from particle_sliders.inference import InferenceBackend,InferenceBinding,native_identity
from particle_sliders.engine import ConditionalParticleGAN,PG_SOURCE_PROFILE,PG_VERSION,engine_options,validate_engine_domain
from particle_sliders.restoration import _restore_all
from .contracts import (BACKEND,DEFAULTS,INITIALIZATION_POLICY,PROTOCOL,SOURCE_PROFILE,WEIGHT_POLICY,
    JOINT2,PAIRED_PROFILES,profile_options,architecture,digest,rate_overrides,validate_options,validate_installed_core)
from .initialization import Construction,construction_for,initialize_owned,validate_receipt
from .native import NativeRuntime,NativeResponse
from .adapter import Critic
from .data import teachers

def capabilities(options):
    return ResponseCapabilities('routed_particle_gan','text','native_final_AR_token_hidden','continuous_vector',
        (1,5120),*profile_options(options)[2:],penalty_input_domain='continuous',base_precisions=('nvfp4',),
        qualification='Full packed native response; pretrained execution and quality unqualified')

CAP=capabilities({})
TEXT_CAP=Capabilities('routed_particle_gan',render=True,render_outputs=('text',),operations=('response','render'),
    base_precisions=('nvfp4',),qualification='Full original head/AR text Source; no pretrained/quality/LR claim')

def validate_training(options):
    validate_options(options,training=True);validate_installed_core(options.get('source_profile') in PAIRED_PROFILES)
    validate_engine_domain((1,5120),response_domain='continuous_vector',**engine_options(options))

def preflight(options,request,staged):
    construction=staged.get('construction')
    if set(staged)!={'construction'}or not isinstance(construction,Construction)or construction.options_sha256!=digest(options)or construction.mode not in('fresh','resume'):raise ValueError('explicit fresh/resume before allocation/optimizers; use open_training')
    if request['native']:raise ValueError('training consumes its complete matched token rows only')

def load_runtime(options):return NativeRuntime(options)

def prepare_training(options,*,construction=None):
    validate_training(options)
    profile = options.get("source_profile")
    paired = profile if profile in PAIRED_PROFILES else None
    if not isinstance(construction,Construction)or construction.options_sha256!=digest(options):raise ValueError('explicit fresh/resume intent required')
    device=torch.device(options['device']);devices=[]if device.type=='cpu'else[device.index]
    runtime=native=None
    try:
        with torch.random.fork_rng(devices=devices):
            from particle_sliders.field_critic import seed_initialization_rng
            seed_initialization_rng(options.get('seed',7),devices)
            runtime=load_runtime(options);native=NativeResponse(runtime,paired=paired)
        rows,conditions=teachers(native,options,construction)
        if not paired and conditions.shape!=(len(rows),5124):raise ValueError('full frozen native5120+four literal condition coordinates required')
        with torch.random.fork_rng(devices=devices):
            seed_initialization_rng(options.get('seed',7),devices)
            if paired == JOINT2:
                from particle_sliders.joint2 import JointComparatorCritic
                from particle_sliders.joint2_game import Joint2Game
                critic = JointComparatorCritic(5120).to(device)
                engine = Joint2Game
            elif paired:
                from particle_sliders.anima_v2 import PairedFormCritic
                from particle_sliders.anima_v2_game import AnimaV2Game
                critic = PairedFormCritic(5120).to(device)
                engine = AnimaV2Game
            else:
                critic = Critic(5120,5124).float().to(device)
                engine = ConditionalParticleGAN
            receipt=initialize_owned(native.slider,critic,construction,options)
            native.fresh_initialization=receipt.as_dict()
        if any(p.device!=device or p.dtype!=torch.float32 for p in native.network.parameters()):raise ValueError('all original trainable Parameters FP32 on one explicit PGdevice required')
        game=engine(native,rows,critic,conditions=conditions,particles=native.network.particles,
            response_domain='continuous_vector',total_steps=options.get('steps',32),batch_size=options.get('batch',2),
            seed=options.get('seed',7),recipe_overrides=rate_overrides(options),preset="unified_v20",
            optimizer_dense_profile='recipe',**engine_options(options))
        spec=INFERENCE.specification(native,model_identity=native.model_identity,protocol=PROTOCOL,
            configuration=dict(architecture=architecture(options),source_profile=options["source_profile"],initialization_policy=options["initialization_policy"],
                weight_policy=WEIGHT_POLICY,initialization=receipt.as_dict()))
        def response(*,index,split,strength,seed):
            del seed
            if split!='train'or type(index)is not int or not 0<=index<len(rows):raise ValueError('exact prepared train row required')
            with torch.no_grad():return native._response(rows[index].row.neutral_ids,scale=strength).detach().clone()
        return Binding(game,native.close,inference=spec,response=response)
    except BaseException as primary:_restore_all([native.close]if native is not None else[runtime.close]if runtime is not None else[],primary=primary);raise

def validate_inference(options,spec):
    config=spec.configuration
    profile, init_policy, _, pg_profile = profile_options(config["architecture"])
    validate_installed_core(profile in PAIRED_PROFILES)
    if set(config)!={'architecture','source_profile','initialization_policy','weight_policy','initialization'}or(config['source_profile'],config['initialization_policy'],config['weight_policy'])!=(profile,init_policy,WEIGHT_POLICY)or spec.identity['protocol']!=PROTOCOL:raise ValueError('exact source-bound RAW artifact required; no old packet retag/migration')
    validate_receipt(config['initialization'],cohort=config['initialization'].get('cohort_id'))
    validate_options(dict(options,**config['architecture']))

def preflight_inference(options,request,spec):
    if request['operation']=='render':
        from .finished_text import validate_request
        validate_request(strength=request['strength'],output_type=request['output_type'],**request['native'])

def prepare_inference(options,spec):
    validate_inference(options,spec);runtime=load_runtime(dict(options,**spec.configuration['architecture']));native=None
    try:
        source=spec.configuration['source_profile'];native=NativeResponse(runtime,paired=source if source in PAIRED_PROFILES else None);native.fresh_initialization=spec.configuration['initialization']
        def render(**request):
            from .finished_text import generate
            return generate(native,**request)
        return InferenceBinding(native.network,native_identity(native,model_identity=native.model_identity,protocol=PROTOCOL),
            native.close,response=native.response,render=render)
    except BaseException as primary:_restore_all([native.close if native is not None else runtime.close],primary=primary);raise

TRAINING=ResponseBackend(BACKEND,CAP,prepare_training,validate_training,configure_capabilities=capabilities,preflight=preflight)
INFERENCE=InferenceBackend(BACKEND,TEXT_CAP,prepare_inference,validate_inference,preflight=preflight_inference)

def config(cohort,**options):
    options.setdefault("source_profile", JOINT2)
    profile, init_policy, version, pg_profile = profile_options(options)
    for key, value in dict(ema_decay=None, initialization_policy=init_policy, pg_version=version,
                           pg_source_profile=pg_profile, penalty_input_domain="continuous").items():
        options.setdefault(key, value)
    return SessionConfig(BACKEND,cohort,**options)

def open_training(config,*,resume=None,**request):
    validate_training(config.options)
    packet=deepcopy(resume)if isinstance(resume,dict)else read_packet(resume)if resume is not None else None
    construction=construction_for(config,packet)
    if packet is not None and not Path(config.options['teacher_cache']).is_file():raise ValueError('strict exact FULL resume requires saved teacher cache; no replay')
    session=TRAINING.open(config,operation='resume'if packet is not None else'train',construction=construction,**request)
    try:
        if packet is not None:session.restore(packet)
        return session
    except BaseException as primary:_restore_all([session.close],primary=primary);raise
