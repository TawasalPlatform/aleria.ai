{
  description = "aleria flake";

  inputs = {
    nixpkgs.url = "nixpkgs/release-23.11";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    with flake-utils.lib; eachSystem [ system.x86_64-linux system.aarch64-linux system.aarch64-darwin ] (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };
        cudatoolkit_joined = with pkgs; symlinkJoin {
          name = "${cudaPackages.cudatoolkit.name}-merged";
          paths = [
            cudaPackages.cudatoolkit.lib
            cudaPackages.cudatoolkit.out
          ];
        };
        stdenv = pkgs.gcc11Stdenv;
      in
      rec {
        devShell = with pkgs; mkShell.override { inherit stdenv; } {
          nativeBuildInputs = [ cmake pkg-config ninja ];
          buildInputs = [ just python3 poetry ninja cudatoolkit_joined ];

          LD_LIBRARY_PATH = "${stdenv.cc.cc.lib}/lib:${linuxPackages_latest.nvidia_x11}/lib";
          CUDA_PATH = cudatoolkit_joined;
          TOKENIZERS_PARALLELISM = false;

          EXTRA_LDFLAGS = "-L/lib -L${linuxPackages_latest.nvidia_x11}/lib";
          EXTRA_CCFLAGS = "-I/usr/include";
        };
        formatter = nixpkgs.legacyPackages.${system}.nixpkgs-fmt;
      });
}
