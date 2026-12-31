#pragma once
#include "server/http.h"
namespace zs {
struct ServerState;
void register_sliding_routes(httplib::Server &, ServerState &);
}
