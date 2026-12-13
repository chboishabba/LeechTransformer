"""Installed CFFI constructor and wrapper controls. No Vulkan driver calls.

Import only the binding, never enumerate or open a physical device.
All functions that can call native Vulkan are replaced on a proxy, not
on the installed module. Actual CFFI values use the installed constructors.
"""
import argparse,hashlib,json,tempfile
from pathlib import Path
from types import SimpleNamespace
from run_dashi_fourier_supervised import instrument,build_identity,icd_identity,need,CORE,LEASE_HEAD
from x369_native_crash_audit import exact_checkout

def probe(vk,out):
    class Fake:
        def __getattr__(self,k):
            if k.startswith("vk"):raise AssertionError("unmocked native call "+k)
            return getattr(vk,k)
    f=Fake();ffi=vk.ffi
    def handle(name,n):return ffi.cast(name,n)
    d=handle("VkDevice",1);physical=handle("VkPhysicalDevice",2)
    sl=handle("VkDescriptorSetLayout",3);layout=handle("VkPipelineLayout",4)
    module=handle("VkShaderModule",5);pipe=handle("VkPipeline",6)
    fence=handle("VkFence",7);queue=handle("VkQueue",8)
    calls=[]
    def returned(name,result=None):
        def call(*a,**kw):calls.append(name);return result
        return call
    f.vkCreateInstance=returned("instance",handle("VkInstance",9))
    f.vkEnumeratePhysicalDevices=returned("enum",[physical])
    f.vkGetPhysicalDeviceQueueFamilyProperties=returned("queue_props",[
        SimpleNamespace(queueFlags=vk.VK_QUEUE_GRAPHICS_BIT|vk.VK_QUEUE_COMPUTE_BIT)])
    f.vkCreateDevice=returned("device",d)
    f.vkCreateDescriptorSetLayout=returned("descriptor",sl)
    f.vkCreatePipelineLayout=returned("layout",layout)
    f.vkCreateShaderModule=returned("shader",module)
    f.vkCreateComputePipelines=returned("pipeline",[pipe])
    f.vkQueueSubmit=returned("submit")
    f.vkWaitForFences=returned("wait")
    f.vkDeviceWaitIdle=returned("idle")
    f.vkDestroyDevice=returned("destroy")
    trace=out/"mock-api.jsonl"
    event,counts=instrument(f,trace,"mock",{})
    info=vk.VkDeviceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        queueCreateInfoCount=1,pQueueCreateInfos=[vk.VkDeviceQueueCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,queueFamilyIndex=0,
            queueCount=1,pQueuePriorities=[1.])],
        pEnabledFeatures=vk.VkPhysicalDeviceFeatures(shaderFloat64=True))
    need(f.vkCreateDevice(physical,info,None)==d,"actual device constructor ABI")
    bindings=[vk.VkDescriptorSetLayoutBinding(binding=i,
        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,descriptorCount=1,
        stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(4)]
    need(f.vkCreateDescriptorSetLayout(d,vk.VkDescriptorSetLayoutCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        bindingCount=4,pBindings=bindings),None)==sl,"descriptor ABI")
    need(f.vkCreatePipelineLayout(d,vk.VkPipelineLayoutCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,setLayoutCount=1,pSetLayouts=[sl],
        pushConstantRangeCount=1,pPushConstantRanges=[vk.VkPushConstantRange(
        stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,offset=0,size=16)]),None)==layout,"layout ABI")
    # Synthetic header only; not an executable shader, never passed to a driver.
    code=bytes.fromhex("0302230700000100000000000100000000000000")
    need(f.vkCreateShaderModule(d,vk.VkShaderModuleCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,codeSize=len(code),pCode=code),None)==module,
        "shader byte capture ABI")
    stage=vk.VkPipelineShaderStageCreateInfo(sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,module=module,pName="main")
    ci=vk.VkComputePipelineCreateInfo(sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        stage=stage,layout=layout)
    need(f.vkCreateComputePipelines(d,vk.VK_NULL_HANDLE,1,[ci],None)==[pipe],"pipeline ABI")
    sub=vk.VkSubmitInfo(sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,commandBufferCount=1,
        pCommandBuffers=[handle("VkCommandBuffer",10)])
    def refuses(fn):
        try:fn()
        except ValueError:return
        raise AssertionError("expected refusal")
    f.vkQueueSubmit(queue,1,[sub],fence)
    refuses(lambda:f.vkQueueSubmit(queue,1,[sub],fence))
    refuses(lambda:f.vkDeviceWaitIdle(d))
    refuses(lambda:f.vkWaitForFences(d,1,[fence],vk.VK_TRUE,90_000_000_001))
    f.vkWaitForFences(d,1,[fence],vk.VK_TRUE,90_000_000_000)
    refuses(lambda:f.vkWaitForFences(d,1,[fence],vk.VK_TRUE,90_000_000_000))
    refuses(lambda:f.vkDestroyDevice(d,None))
    f.vkDeviceWaitIdle(d);f.vkDestroyDevice(d,None)
    rows=[json.loads(s) for s in trace.read_text().splitlines()]
    p=[r for r in rows if r["kind"]=="compute_pipeline.begin"][0]["pipelines"][0]
    h=hashlib.sha256(code).hexdigest()
    need(p["shader_sha256"]==h and (out/(h+".spv")).read_bytes()==code
        and p["entry"]=="main" and p["layout"]["push_ranges"][0]["size"]==16
        and len(p["layout"]["sets"][0]["bindings"])==4,"actual captured ABI fields")
    need(counts==dict(submit=1,wait=1,idle=1,destroy_device=1),"exact mocked debt lifecycle")
    need(calls==["queue_props","device","descriptor","layout","shader","pipeline","submit","wait","idle","destroy"],
        "refusals before mocked native entry")
    return dict(schema="dashi.fourier-supervisor-cffi-host.v1",passed=True,
        scope="actual installed CFFI constructors with mock driver functions",
        controls=5,api_counts=counts,physical_execution=False,gpu_commands=0)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("core-root","lease-root","native-receipt","icd","output"):
        ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args()
    exact_checkout(a.core_root,CORE);exact_checkout(a.lease_root,LEASE_HEAD)
    b=build_identity(a.native_receipt);i=icd_identity(a.icd)
    import vulkan as vk
    out=a.output.resolve();out.mkdir(mode=0o700,exist_ok=False)
    row=probe(vk,out)
    row.update(core_head=CORE,lease_head=LEASE_HEAD,build=b,driver=i,
        binding_path=str(Path(vk.__file__).resolve()))
    (out/"receipt.json").write_text(json.dumps(row,indent=2)+"\n")
    print(json.dumps(row))
if __name__=="__main__":main()
