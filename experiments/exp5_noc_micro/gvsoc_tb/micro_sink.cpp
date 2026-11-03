// SPDX-License-Identifier: Apache-2.0
// Experiment 5 micro-benchmark sink: a router-like input FIFO on the 'floonoc_link' protocol.
// req() pushes (visible one cycle later, like vp::Queue push_back(req, 1)) and returns true when
// the FIFO holds more than `queue` flits; one flit is consumed per cycle when the ready pattern is 1;
// unstall() is sent when a pop brings the FIFO back to `queue` (the router's rule).
// Every arrival (= a transfer on the last router output) is logged: `cycle src_id`.
#include <vp/vp.hpp>
#include <cstdio>
#include <deque>
#include <string>
#include "../../../pulp/pulp/chips/soft_hier_old/floonoc_v2/floonoc_v2.hpp"
#include "../../../pulp/pulp/chips/soft_hier_old/floonoc_v2/floonoc_link_v2.hpp"

class MicroSink : public vp::Component
{
public:
    MicroSink(vp::ComponentConf &config);
    void stop() override;
    ~MicroSink() { this->stop(); }

private:
    static bool link_req(vp::Block *__this, SoftHierFloonocReqV2 *req, int id);
    static void fsm_handler(vp::Block *__this, vp::ClockEvent *event);
    bool ready(int64_t cycle);
    SoftHierFloonocLinkSlave input;
    vp::ClockEvent fsm_event;
    vp::ClockEvent end_event;
    static void end_handler(vp::Block *__this, vp::ClockEvent *event);
    void reset(bool active) override;
    int64_t end_cycle;
    int queue;
    std::string pattern;       // '0'/'1' per cycle from ready_start; repeated if ready_repeat
    bool repeat;
    int64_t ready_start;
    std::deque<std::pair<int64_t, SoftHierFloonocReqV2 *>> fifo;
    FILE *log = nullptr;
    int64_t expected, received = 0;
};

MicroSink::MicroSink(vp::ComponentConf &config)
    : vp::Component(config), input(0, &MicroSink::link_req), fsm_event(this, &MicroSink::fsm_handler),
      end_event(this, &MicroSink::end_handler)
{
    this->new_slave_port("input", &this->input);
    this->queue = get_js_config()->get_int("queue");
    this->pattern = get_js_config()->get("ready_pattern")->get_str();
    this->repeat = get_js_config()->get("ready_repeat")->get_bool();
    this->ready_start = get_js_config()->get_int("ready_start");
    this->expected = get_js_config()->get_int("expected");
    this->end_cycle = get_js_config()->get_int("end_cycle");
    std::string path = get_js_config()->get("log")->get_str();
    this->log = std::fopen(path.c_str(), "w");
}

void MicroSink::reset(bool active)
{
    if (!active && this->end_cycle > 0) this->end_event.enqueue(this->end_cycle);
}

void MicroSink::end_handler(vp::Block *__this, vp::ClockEvent *event)
{
    MicroSink *_this = (MicroSink *)__this;
    _this->stop();
    _this->time.get_engine()->quit(0);
}

void MicroSink::stop()
{
    if (this->log) { std::fclose(this->log); this->log = nullptr; }
}

bool MicroSink::ready(int64_t cycle)
{
    if (this->pattern.empty() || cycle < this->ready_start) return true;
    int64_t i = cycle - this->ready_start;
    if (i >= (int64_t)this->pattern.size())
    {
        if (!this->repeat) return true;
        i %= this->pattern.size();
    }
    return this->pattern[i] == '1';
}

bool MicroSink::link_req(vp::Block *__this, SoftHierFloonocReqV2 *req, int id)
{
    MicroSink *_this = (MicroSink *)__this;
    int64_t now = _this->clock.get_cycles();
    if (_this->log) std::fprintf(_this->log, "%ld %lu\n", (long)now, (unsigned long)req->initiator_addr);
    _this->fifo.push_back({now + 1, req});
    _this->fsm_event.enqueue();
    return (int)_this->fifo.size() > _this->queue;
}

void MicroSink::fsm_handler(vp::Block *__this, vp::ClockEvent *event)
{
    MicroSink *_this = (MicroSink *)__this;
    int64_t now = _this->clock.get_cycles();
    if (!_this->fifo.empty() && _this->fifo.front().first <= now && _this->ready(now))
    {
        delete _this->fifo.front().second;
        _this->fifo.pop_front();
        _this->received++;
        if ((int)_this->fifo.size() == _this->queue) _this->input.unstall();
        if (_this->expected > 0 && _this->received == _this->expected)
        {
            _this->stop();
            _this->time.get_engine()->quit(0);
            return;
        }
    }
    if (!_this->fifo.empty()) _this->fsm_event.enqueue();
}

extern "C" vp::Component *gv_new(vp::ComponentConf &config)
{
    return new MicroSink(config);
}
