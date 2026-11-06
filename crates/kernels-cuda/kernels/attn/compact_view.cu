#include <cstdint>
#include <cuda_runtime.h>
namespace pie::attn::compact_view {
// One GPU pass per attention plan/forward. No K/V copying and no host readback.
// Compact only metadata: page IDs and exact visibility bits within each page.
__global__ void build(const int* qo, const int* source_ids, const int* source_ip,
    const int* source_last, const uint8_t* source_bits, const int* mask_ip,
    uint32_t* meta, uint32_t capacity, uint32_t splits, const uint32_t* live) {
    const uint32_t tid=threadIdx.x, lane=tid%32, warp=tid/32;
    auto* ids=meta+16;
    auto* bits=reinterpret_cast<uint16_t*>(ids+capacity);
    auto* req=reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(bits)+((capacity*2+3)&~3u));
    auto* qt=req+splits;auto* kt=qt+splits;
    auto* valid=reinterpret_cast<uint8_t*>(kt+splits);
    __shared__ uint32_t count,warp_counts[8];
    const int pages=source_ip[1]-source_ip[0];
    const int length=pages>0 ? (pages-1)*16+source_last[0] : 0;
    const bool active=qo[1]-qo[0]==1 && (!live || live[0]>0);
    const int offset=mask_ip[0];
    const uint8_t* source=offset<0 ? source_bits+(-int64_t(offset)-1)+8 : source_bits+offset;
    if(tid==0) count=0;
    __syncthreads();
    for(uint32_t first=0;first<uint32_t(pages)&&active;first+=256){
        const uint32_t page=first+tid;
        uint16_t flags=0;
        if(page<uint32_t(pages)&&page<capacity){
            const uint32_t at=page*16;
            flags=source[at/8];
            if(at+8<uint32_t(length))flags|=uint16_t(source[at/8+1])<<8;
            const uint32_t n=min(16u,uint32_t(length)-at);
            flags &= uint16_t((1u<<n)-1);
        }
        const uint32_t votes=__ballot_sync(0xffffffff,flags!=0);
        if(lane==0)warp_counts[warp]=__popc(votes);
        __syncthreads();
        uint32_t rank=__popc(votes&((1u<<lane)-1));
        for(uint32_t w=0;w<warp;++w)rank+=warp_counts[w];
        if(flags){const uint32_t dst=count+rank;ids[dst]=source_ids[source_ip[0]+page];bits[dst]=flags;}
        __syncthreads();
        if(tid==0)for(uint32_t w=0;w<8;++w)count+=warp_counts[w];
        __syncthreads();
    }
    // 128-token chunks at short visible lengths, growing to fit the reserved
    // split capacity. Preserve a 128-token tile boundary for both head widths.
    const uint32_t chunk_pages=max(8u,((count+splits-1)/splits+7)/8*8);
    const uint32_t chunks=(count+chunk_pages-1)/chunk_pages;
    for(uint32_t s=tid;s<splits;s+=256){req[s]=0;qt[s]=0;kt[s]=s;valid[s]=active&&s<chunks;}
    if(tid==0){
        // Preserve the original final page's extent. Its unwritten tail may
        // contain NaNs/stale data and must never participate in a PV product.
        uint32_t last_len=16;
        if(active && pages>0 && count>0){
            const uint32_t n=source_last[0], at=(pages-1)*2;
            uint32_t flags=source[at];
            if(n>8)flags|=uint32_t(source[at+1])<<8;
            if(flags&((1u<<n)-1))last_len=n;
        }
        meta[0]=0;meta[1]=count;meta[2]=last_len;meta[3]=0;meta[4]=count*2;
        meta[5]=chunk_pages*16;meta[6]=0;meta[7]=chunks;
        meta[8]=0;meta[9]=chunks;meta[10]=active?1:0;
    }
}
}
