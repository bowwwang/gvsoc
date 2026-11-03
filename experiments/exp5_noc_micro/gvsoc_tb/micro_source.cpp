// SPDX-License-Identifier: Apache-2.0
// Experiment 5 micro-benchmark source: drives single-flit wide read-response flits into a SoftHier
// FlooNoC v2 router input over the 'floonoc_link' protocol, exactly like an upstream router output:
// send one flit per cycle while not stalled; req() returning true means the receiver is full, then
// wait for unstall() (handled one cycle later, as the router FSM does).
#include <vp/vp.hpp>
#include <sstream>
#include <vector>
#include "../../../pulp/pulp/chips/soft_hier_old/floonoc_v2/floonoc_v2.hpp"
#include "../../../pulp/pulp/chips/soft_hier_old/floonoc_v2/floonoc_link_v2.hpp"

class MicroSource : public vp::Component
{
public:
    MicroSource(vp::ComponentConf &config);
    void reset(bool active) override;

private:
    static void fsm_handler(vp::Block *__this, vp::ClockEvent *event);
    static void unstall(vp::Block *__this, int id);
    SoftHierFloonocLinkMaster output;
    vp::ClockEvent fsm_event;
    int src_id, dest_x, dest_y;
    std::vector<std::pair<int, int>> dests;   // optional destination set (mixed-destination tests)
    bool dest_random;
    uint64_t lcg;
    int64_t nb_flits, sent = 0, start_cycle;
    double rate;           // offered rate in flits/cycle (credit accumulator)
    double credit = 0;
    bool stalled = false;
};

MicroSource::MicroSource(vp::ComponentConf &config)
    : vp::Component(config), output(0, &MicroSource::unstall), fsm_event(this, &MicroSource::fsm_handler)
{
    this->new_master_port("output", &this->output);
    this->src_id = get_js_config()->get_int("src_id");
    this->dest_x = get_js_config()->get_int("dest_x");
    this->dest_y = get_js_config()->get_int("dest_y");
    this->nb_flits = get_js_config()->get_int("nb_flits");
    this->start_cycle = get_js_config()->get_int("start_cycle");
    this->rate = get_js_config()->get("rate")->get_double();
    // "x:y;x:y;..." -> per-flit destination, random (LCG seeded by src_id) or round-robin
    std::stringstream ss(get_js_config()->get("dests")->get_str());
    std::string item;
    while (std::getline(ss, item, ';'))
        if (!item.empty()) this->dests.push_back({std::stoi(item.substr(0, item.find(':'))), std::stoi(item.substr(item.find(':') + 1))});
    this->dest_random = get_js_config()->get("dest_random")->get_bool();
    this->lcg = 0x9e3779b97f4a7c15ULL * (this->src_id + 1);
}

void MicroSource::reset(bool active)
{
    if (!active)
    {
        this->fsm_event.enqueue(this->start_cycle > 0 ? this->start_cycle : 1);
    }
}

void MicroSource::unstall(vp::Block *__this, int id)
{
    MicroSource *_this = (MicroSource *)__this;
    _this->stalled = false;
    _this->fsm_event.enqueue();
}

void MicroSource::fsm_handler(vp::Block *__this, vp::ClockEvent *event)
{
    MicroSource *_this = (MicroSource *)__this;
    if (_this->sent >= _this->nb_flits) return;
    if (_this->credit < 1.0) _this->credit += _this->rate;
    if (!_this->stalled && _this->credit >= 1.0)
    {
        auto *req = new SoftHierFloonocReqV2();
        req->prepare();
        req->collective = {};
        req->is_first = req->is_last = true;
        req->is_rsp = true;
        req->wide = true;
        req->is_address = false;
        req->burst = nullptr;
        req->owns_beat = false;
        req->initiator_addr = _this->src_id;
        req->set_addr(_this->sent);
        req->set_size(64);
        req->set_is_write(false);
        req->dest_x = _this->dest_x;
        req->dest_y = _this->dest_y;
        if (!_this->dests.empty())
        {
            size_t k;
            if (_this->dest_random)
            {
                _this->lcg = _this->lcg * 6364136223846793005ULL + 1442695040888963407ULL;
                k = (_this->lcg >> 33) % _this->dests.size();
            }
            else
                k = _this->sent % _this->dests.size();
            req->dest_x = _this->dests[k].first;
            req->dest_y = _this->dests[k].second;
        }
        req->src_x = req->src_y = 0;
        req->inject_x = -1;
        _this->credit -= 1.0;
        _this->sent++;
        _this->stalled = _this->output.req(req);
    }
    if (!_this->stalled && _this->sent < _this->nb_flits) _this->fsm_event.enqueue();
}

extern "C" vp::Component *gv_new(vp::ComponentConf &config)
{
    return new MicroSource(config);
}
