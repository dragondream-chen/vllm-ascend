// External torch extension for the R207/1116796f A5 image. No service patch.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl.h>
#include <aclnnop/aclnn_apply_top_k_top_p.h>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace {
constexpr int M=256, V=129280, CAP=32;
constexpr size_t matrix_bytes=size_t(M)*V*sizeof(float);
void checked(int rc,const char* expr) {
    if (rc) {
        const char* msg=aclGetRecentErrMsg();
        TORCH_CHECK(false, "ModelRI ",expr," rc=",rc," ",msg?msg:"");
    }
}
#define CHECK_ACL(expr) checked((expr),#expr)

struct State {
    aclmdlRI model{};
    aclrtStream execution{};
    std::vector<aclrtStream> streams,bound;
    std::vector<void*> memory;
    std::vector<aclTensor*> tensors;
    void *x{}, *p{}, *out{}, *bad{}, *cap{}, *zero{};
    void *marker{}, *one{}, *two{};
    std::mutex submission;
    bool active=true;
    int64_t allocated=0;
    void* allocate(size_t size) {
        if (!size) return nullptr;
        void* ptr{};
        CHECK_ACL(aclrtMalloc(&ptr,size,ACL_MEM_MALLOC_HUGE_FIRST));
        memory.push_back(ptr);
        allocated+=size;
        return ptr;
    }
    aclTensor* tensor(void* ptr,std::vector<int64_t> shape) {
        std::vector<int64_t> stride(shape.size(),1);
        for (int i=int(shape.size())-2;i>=0;--i) stride[i]=stride[i+1]*shape[i+1];
        auto* t=aclCreateTensor(shape.data(),shape.size(),ACL_FLOAT,stride.data(),0,
                                ACL_FORMAT_ND,shape.data(),shape.size(),ptr);
        TORCH_CHECK(t,"ModelRI aclCreateTensor failed");
        tensors.push_back(t);
        return t;
    }
    aclrtStream new_stream() {
        aclrtStream s{};
        CHECK_ACL(aclrtCreateStreamWithConfig(&s,0,ACL_STREAM_PERSISTENT));
        streams.push_back(s);
        return s;
    }
    void bind(aclrtStream s,uint32_t kind) {
        CHECK_ACL(aclmdlRIBindStream(model,s,kind));
        bound.push_back(s);
    }
    static void host_to_device(void* dst,const void* src,size_t bytes) {
        CHECK_ACL(aclrtMemcpy(dst,bytes,src,bytes,ACL_MEMCPY_HOST_TO_DEVICE));
    }
    static int d2d(void* dst,const void* src,size_t bytes,aclrtStream stream) {
        return aclrtMemcpyAsync(dst,bytes,src,bytes,ACL_MEMCPY_DEVICE_TO_DEVICE,stream);
    }
    void initialize(aclrtStream current) {
        execution=current;
        x=allocate(matrix_bytes); p=allocate(M*sizeof(float)); out=allocate(matrix_bytes);
        bad=allocate(4); cap=allocate(4); zero=allocate(4);
        marker=allocate(4); one=allocate(4); two=allocate(4);
        const int32_t numbers[]={0,1,2,CAP};
        host_to_device(zero,&numbers[0],4); host_to_device(one,&numbers[1],4);
        host_to_device(two,&numbers[2],4); host_to_device(cap,&numbers[3],4);
        uint64_t bytes{}; aclOpExecutor* op{};
        CHECK_ACL(aclnnApplyTopKTopPGetWorkspaceSize(tensor(x,{M,V}),tensor(p,{M}),nullptr,
                                                     tensor(out,{M,V}),&bytes,&op));
        void* workspace=allocate(bytes);
        auto head=new_stream(), check_nonnegative=new_stream(), fast=new_stream(), full=new_stream(), join=new_stream();
        CHECK_ACL(aclmdlRIBuildBegin(&model,0));
        bind(head,ACL_MODEL_STREAM_FLAG_HEAD);
        for (auto s:{check_nonnegative,fast,full,join}) bind(s,ACL_MODEL_STREAM_FLAG_DEFAULT);
        // Both switches on each individual stream have disjoint predicates.
        // An invalid negative count therefore cannot activate both output paths.
        CHECK_ACL(aclrtSwitchStream(bad,ACL_RT_GREATER,cap,ACL_RT_SWITCH_INT32,full,nullptr,head));
        CHECK_ACL(aclrtSwitchStream(bad,ACL_RT_LESS_OR_EQUAL,cap,ACL_RT_SWITCH_INT32,check_nonnegative,nullptr,head));
        CHECK_ACL(aclrtSwitchStream(bad,ACL_RT_LESS,zero,ACL_RT_SWITCH_INT32,full,nullptr,check_nonnegative));
        CHECK_ACL(aclrtSwitchStream(bad,ACL_RT_GREATER_OR_EQUAL,zero,ACL_RT_SWITCH_INT32,fast,nullptr,check_nonnegative));
        // The fast output was initialized from ready_result on the caller's stream.
        CHECK_ACL(d2d(marker,one,4,fast));
        CHECK_ACL(aclrtActiveStream(join,fast));
        CHECK_ACL(aclnnApplyTopKTopP(workspace,bytes,op,full));
        CHECK_ACL(d2d(marker,two,4,full));
        CHECK_ACL(aclrtActiveStream(join,full));
        CHECK_ACL(aclmdlRIEndTask(model,join));
        CHECK_ACL(aclmdlRIBuildEnd(model,nullptr));
        smoke();
    }
    // Startup only. Reject a build that cannot execute both native branches on
    // the installed driver. Caller may opt out before any service request is queued.
    void smoke() {
        std::array<float,M> ps; ps.fill(.95f);
        host_to_device(p,ps.data(),sizeof(ps));
        CHECK_ACL(aclrtMemset(x,matrix_bytes,0,matrix_bytes));
        const float sentinel=7.f;
        for (int32_t n:{0,33,32}) {
            int32_t missing=-1,mark=-1;
            float sample=0;
            host_to_device(bad,&n,4); host_to_device(marker,&missing,4);
            host_to_device(out,&sentinel,sizeof(sentinel));
            CHECK_ACL(aclmdlRIExecuteAsync(model,execution));
            CHECK_ACL(aclrtSynchronizeStream(execution));
            CHECK_ACL(aclrtMemcpy(&mark,4,marker,4,ACL_MEMCPY_DEVICE_TO_HOST));
            CHECK_ACL(aclrtMemcpy(&sample,4,out,4,ACL_MEMCPY_DEVICE_TO_HOST));
            const bool fast=n<=CAP;
            TORCH_CHECK(mark==(fast?1:2) && (fast?sample==sentinel:(sample==0.f || sample==-INFINITY)),
                        "ModelRI startup branch mismatch count=",n," marker=",mark," sample=",sample);
        }
    }
    // All commands enter a single torch_npu custom submission callback. No
    // host-visible predicate, queue drain, event wait or device synchronization here.
    int enqueue(const at::Tensor& logits,const at::Tensor& probs,const at::Tensor& ready,
                const at::Tensor& count,const at::Tensor& result) {
        std::lock_guard<std::mutex> guard(submission);
        int rc=d2d(x,logits.const_data_ptr(),matrix_bytes,execution);
        if (!rc) rc=d2d(p,probs.const_data_ptr(),M*sizeof(float),execution);
        if (!rc) rc=d2d(out,ready.const_data_ptr(),matrix_bytes,execution);
        if (!rc) rc=d2d(bad,count.const_data_ptr(),sizeof(int32_t),execution);
        if (!rc) rc=aclmdlRIExecuteAsync(model,execution);
        if (!rc) rc=d2d(result.mutable_data_ptr(),out,matrix_bytes,execution);
        return rc;
    }
    void release() {
        if (!active) return;
        active=false;
        for (auto s:bound) aclmdlRIUnbindStream(model,s);
        if (model) aclmdlRIDestroy(model);
        for (auto s:streams) aclrtDestroyStream(s);
        for (auto* t:tensors) aclDestroyTensor(t);
        for (auto ptr:memory) aclrtFree(ptr);
    }
};

using Key=std::pair<int,c10::StreamId>;
struct Registry {
    std::mutex lock;
    std::map<Key,std::shared_ptr<State>> items;
};
Registry& registry() {
    // Explicit shutdown releases native objects; process exit releases the
    // context. Never call ACL destructors after Python tears down torch_npu.
    static Registry* reg=new Registry;
    return *reg;
}
Key key(const c10_npu::NPUStream& s) {return {s.device_index(),s.id()};}

int64_t warmup(const at::Tensor& anchor,int64_t capacity) {
    TORCH_CHECK(capacity==CAP,"bridge supports only cap=32");
    c10::DeviceGuard guard(anchor.device());
    auto s=c10_npu::getCurrentNPUStream(anchor.get_device());
    auto& r=registry();
    std::lock_guard<std::mutex> lock(r.lock);
    auto it=r.items.find(key(s));
    if (it!=r.items.end()) return it->second->allocated;
    auto state=std::make_shared<State>();
    // Drain torch_npu submission queue here only, before first construction.
    auto current=s.stream();
    CHECK_ACL(aclrtSynchronizeStream(current));
    try {state->initialize(current);}
    catch (...) {state->release();throw;}
    r.items.emplace(key(s),state);
    return state->allocated;
}

at::Tensor select_fallback(const at::Tensor& x,const at::Tensor& p,const at::Tensor& ready,
                           const at::Tensor& bad,int64_t capacity) {
    TORCH_CHECK(capacity==CAP && x.dim()==2 && x.size(0)==M && x.size(1)==V,"expected M256 V129280 cap32");
    TORCH_CHECK(x.scalar_type()==at::kFloat && p.scalar_type()==at::kFloat &&
          ready.scalar_type()==at::kFloat && bad.scalar_type()==at::kInt,"invalid bridge dtypes");
    TORCH_CHECK(p.dim()==1 && p.size(0)==M && ready.sizes()==x.sizes() &&
              bad.numel()==1 && bad.dim()<=1,"invalid bridge shapes");
    for (const auto* t:{&x,&p,&ready,&bad})
        TORCH_CHECK(t->device()==x.device() && t->is_contiguous(),"bridge requires same device and contiguous buffers");
    c10::DeviceGuard device_guard(x.device());
    auto s=c10_npu::getCurrentNPUStream(x.get_device());
    auto& registry_ref=registry();
    std::lock_guard<std::mutex> lock(registry_ref.lock);
    auto it=registry_ref.items.find(key(s));
    TORCH_CHECK(it!=registry_ref.items.end(),"ModelRI not warmed up on this device/stream");
    auto state=it->second;
    aclmdlRICaptureStatus capture_status{};
    aclmdlRI captured_model{};
    // Query host-side capture state on the already-resolved ACL stream. Do not
    // request a fresh raw stream through the default queue-draining accessor.
    CHECK_ACL(aclmdlRICaptureGetInfo(state->execution,&capture_status,&captured_model));
    TORCH_CHECK(capture_status==ACL_MODEL_RI_CAPTURE_STATUS_NONE,"ModelRI requires an eager stream");
    auto result=at::empty_like(x);
    // Protect allocations originating on another stream until this stream is
    // done. Retain the Tensor headers until the backend callback is submitted.
    for (const auto* t:{&x,&p,&ready,&bad})
        c10_npu::NPUCachingAllocator::recordStream(t->storage().data_ptr(),s);
    at_npu::native::OpCommand::RunOpApi("Dsv41ModelRiTopPFallback",
        [state,x,p,ready,bad,result]() {return state->enqueue(x,p,ready,bad,result);}, false);
    return result;
}

void close_bridge_state(const at::Tensor& anchor) {
    c10::DeviceGuard guard(anchor.device());
    auto s=c10_npu::getCurrentNPUStream(anchor.get_device());
    auto& r=registry();
    std::lock_guard<std::mutex> lock(r.lock);
    auto it=r.items.find(key(s));
    if (it==r.items.end()) return;
    CHECK_ACL(aclrtSynchronizeStream(s.stream()));
    it->second->release();
    r.items.erase(it);
}
} // namespace

TORCH_LIBRARY(dsv41_modelri, m) {
    m.def("warmup(Tensor anchor, int cap) -> int");
    m.def("select_fallback(Tensor logits, Tensor p, Tensor ready_result, Tensor bad_count, int cap) -> Tensor");
    m.def("close(Tensor anchor) -> ()");
}
TORCH_LIBRARY_IMPL(dsv41_modelri, PrivateUse1, m) {
    m.impl("warmup",TORCH_FN(warmup));
    m.impl("select_fallback",TORCH_FN(select_fallback));
    m.impl("close",TORCH_FN(close_bridge_state));
}
